# SPDX-License-Identifier: Apache-2.0
"""Instrument just the TP coordinator of one isolated offline worker."""

from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

import torch


class Collectives:
    def __init__(self, group, single: bool):
        self.single = single
        self.group = group
        self.trace = None
        self.active = False
        self.counts = Counter()
        self.steps = []
        self.site = "input"
        self._overrides = ExitStack()

    def install(self):
        tp = self.group
        if self.single:
            if tp.world_size != 1 or tp.device_communicator is not None:
                raise RuntimeError("Expected an isolated singleton TP coordinator")
            self._replace(tp, "world_size", 8)
            self._replace(tp, "ranks", list(range(8)))
        if tp.rank_in_group != 0 or tp.world_size != 8:
            raise RuntimeError("Expected logical rank zero of TP8")
        # Embedding calls torch.ops.vllm.all_reduce directly. Both this and
        # ordinary vLLM TP calls reach the coordinator's out-of-place methods.
        self._reduce = tp._all_reduce_out_place
        self._gather = tp._all_gather_out_place
        self._replace(tp, "_all_reduce_out_place", self.reduce)
        self._replace(tp, "_all_gather_out_place", self.gather)
        self._replace(tp, "_reduce_scatter_out_place", self.unsupported)
        if not self.single:
            from vllm_ascend.ops import register_custom_ops

            # With a real communicator Ascend's MoE uses dist.all_reduce
            # directly. The singleton already goes through the coordinator.
            comm = tp.device_communicator
            if comm is not None and getattr(comm, "quantized_ar", None) is None:
                self._inplace = register_custom_ops._tensor_model_parallel_all_reduce_inplace
                self._replace(register_custom_ops, "_tensor_model_parallel_all_reduce_inplace", self.inplace)

    def _replace(self, obj, key, value):
        self._overrides.enter_context(patch.object(obj, key, value))

    def close(self):
        self._overrides.close()

    @staticmethod
    def unsupported(*args, **kwargs):
        raise RuntimeError("Unexpected reduce-scatter in pure TP8. Disable sequence parallelism.")

    def _exchange(self, op, tensor, compute):
        if self.active:
            self.counts[op] += 1
            if self.trace is not None:
                name = f"step{len(self.steps) - 1}/{self.site}/{op}"
                return self.trace.exchange(name, tensor, compute)
        if not self.single:
            return compute()
        if op == "sum":
            # The out-of-place torch op cannot return an alias.
            return tensor.clone()
        return torch.cat([tensor] * 8, dim=int(op.split(":")[1]))

    def reduce(self, tensor):
        return self._exchange("sum", tensor, lambda: self._reduce(tensor))

    def gather(self, tensor, dim):
        return self._exchange(f"gather:{dim % tensor.ndim}", tensor, lambda: self._gather(tensor, dim))

    def inplace(self, tensor):
        def compute():
            self._inplace(tensor)
            return tensor

        self._exchange("sum", tensor, compute)
