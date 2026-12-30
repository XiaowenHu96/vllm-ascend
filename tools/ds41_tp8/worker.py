# SPDX-License-Identifier: Apache-2.0
"""Dedicated workers for the offline test. Production workers are unchanged."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from vllm.distributed import get_tp_group

from vllm_ascend.worker.worker import NPUWorker

from .collectives import Collectives
from .trace import Trace


class CaptureWorker(NPUWorker):
    single = False
    session = None

    def _init_worker_distributed_environment(self):
        p = self.parallel_config
        if (p.tensor_parallel_size, p.world_size) != (8, 8) or p.enable_expert_parallel or p.use_sequence_parallel_moe:
            raise RuntimeError("Only pure TP8 with EP and SP disabled is supported")
        if self.single:
            # Initialize real singleton process groups, then restore the TP8
            # model config before constructing any layers or weight loaders.
            with patch.object(p, "world_size", 1), patch.object(p, "tensor_parallel_size", 1):
                super()._init_worker_distributed_environment()
        else:
            super()._init_worker_distributed_environment()
        if self.rank == 0:
            self.session = Collectives(get_tp_group(), self.single)
            self.session.install()

    def _mark(self, name, module, args):
        self.session.site = name

    def start_case(self, mode, path, rtol, atol):
        if self.rank:
            return
        if self.single != (mode != "record"):
            raise RuntimeError("Trace mode does not match worker topology")
        s = self.session
        s.counts.clear()
        s.steps.clear()
        s.trace = Trace(Path(path), mode, rtol=rtol, atol=atol) if mode != "bypass" else None
        self._hooks = []
        # The Flash checkpoint can expose a vision wrapper for text-only requests.
        model = self.get_model()
        layers = getattr(model, "language_model", model).model.layers
        if len(layers) != 40:
            raise RuntimeError(f"Expected the 40-layer Flash decoder, got {len(layers)} layers")
        for i, layer in enumerate(layers):
            for name, module in (("attention", layer.self_attn), ("moe", layer.mlp)):
                self._hooks.append(module.register_forward_pre_hook(partial(self._mark, f"L{i}/{name}")))
        s.active = True
        return {"physical": torch.distributed.get_world_size(), "logical": get_tp_group().world_size}

    def execute_model(self, scheduler_output):
        s = self.session
        if s is not None and s.active and scheduler_output.total_num_scheduled_tokens:
            s.steps.append(list(scheduler_output.num_scheduled_tokens.values()))
            s.site = "input"
        result = super().execute_model(scheduler_output)
        if s is not None:
            s.site = "logits"
        return result

    def finish_case(self):
        if self.rank:
            return
        s = self.session
        s.active = False
        for hook in self._hooks:
            hook.remove()
        stats = s.trace.finish() if s.trace is not None else {}
        s.trace = None
        return {"steps": s.steps, "counts": dict(s.counts), **stats}

    def shutdown(self):
        if self.session is not None:
            self.session.close()
        super().shutdown()


class SingleWorker(CaptureWorker):
    single = True
