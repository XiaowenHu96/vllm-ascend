# SPDX-License-Identifier: Apache-2.0
"""Run with python -m tools.ds41_tp8.run from the vLLM-Ascend checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from .cases import CASES, prompts, validate

SETTINGS = dict(
    tokenizer_mode="deepseek_v41",
    quantization="deepseek_v4_fp8",
    tensor_parallel_size=8,
    pipeline_parallel_size=1,
    data_parallel_size=1,
    enable_expert_parallel=False,
    block_size=128,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=8,
    swa_bounded_replay=False,
    enforce_eager=True,
    enable_prefix_caching=False,
    async_scheduling=False,
    seed=0,
    engram_config={"cpu_offload": True},
    additional_config={"multistream_overlap_shared_expert": True, "combine_quant_mode": 4},
)


def run_case(llm, args, case, identity):
    from vllm import SamplingParams

    path = args.directory / case
    ids = prompts(llm.get_tokenizer(), case)
    spec = {"version": 1, "case": case, "inputs": ids, "max_tokens": args.tokens, **identity}
    manifest = path / "case.json"
    if args.mode == "record":
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
    elif args.mode == "replay":
        expected = json.loads(manifest.read_text())
        if expected["spec"] != spec:
            raise ValueError(f"Replay inputs, model, or settings differ for {case}")
    start = llm.collective_rpc("start_case", args=(args.mode, str(path), args.rtol, args.atol))[0]
    print(f"BEGIN {case} {start}", flush=True)
    # An MP engine can otherwise start prefill while the client is still
    # submitting the next prompt. Pause scheduling only, keeping all weights.
    llm.sleep(level=0, mode="keep")
    try:
        llm.enqueue(
            [{"prompt_token_ids": row} for row in ids],
            sampling_params=SamplingParams(temperature=0, max_tokens=args.tokens, ignore_eos=True),
            use_tqdm=False,
        )
    finally:
        llm.wake_up(tags=["scheduling"])
    samples = llm.wait_for_completion(use_tqdm=False)
    stats = llm.collective_rpc("finish_case")[0]
    outputs = [list(sample.outputs[0].token_ids) for sample in samples]
    print(f"RESULT {case} {stats} {outputs}", flush=True)
    if len(outputs) != len(ids) or any(len(row) != args.tokens for row in outputs):
        raise AssertionError("Incomplete generation")
    validate(stats, CASES[case], args.tokens)
    if args.mode == "record":
        manifest.write_text(json.dumps({"spec": spec, "stats": stats, "outputs": outputs}, indent=2) + "\n")
    if args.mode == "replay" and (expected["outputs"] != outputs or expected["stats"]["steps"] != stats["steps"]):
        raise AssertionError(f"Output tokens or scheduler steps differ for {case}")
    print(f"PASS {args.mode} {case}", flush=True)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bypass", "record", "replay"))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--directory", type=Path, help="Capture root. Record to an absolute path outside Git.")
    parser.add_argument("--cases", choices=list(CASES), nargs="+", default=list(CASES))
    parser.add_argument("--tokens", type=int, default=5)
    parser.add_argument("--rtol", type=float, default=0.01)
    parser.add_argument("--atol", type=float, default=0.01)
    args = parser.parse_args()
    if args.mode != "bypass" and args.directory is None:
        parser.error("--directory is required for record and replay")
    # An empty shell variable becomes Path(".") and could publish model data with a checkout.
    if args.mode == "record" and not args.directory.is_absolute():
        parser.error("record requires an absolute --directory outside Git")
    args.directory = (args.directory or Path.cwd()).resolve()
    if args.mode == "record":
        if any((p / ".git").exists() for p in (args.directory, *args.directory.parents)):
            parser.error("record requires a --directory outside Git")
        for case in args.cases:
            if (args.directory / case).exists():
                parser.error(f"Capture already exists at {args.directory / case}")
    if not 2 <= args.tokens <= 128:
        parser.error("use 2 to 128 tokens to include decode")
    return args


def main():
    args = _parse_args()
    record = args.mode == "record"
    if record:
        os.umask(0o077)
    # Use the managed engine lifecycle even for the single-worker executor.
    # In-process A5 teardown can leave background compiler threads waiting.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    # Worker bootstrap must be configured before importing vLLM.
    import torch
    import torch_npu  # noqa: F401
    from vllm import LLM

    if torch.npu.device_count() != (8 if record else 1):
        raise RuntimeError("Expose eight devices for record or one for bypass/replay")
    torch.npu.set_device(0)
    identity = {
        "settings": SETTINGS,
        "checkpoint": {
            name: hashlib.sha256((args.model / name).read_bytes()).hexdigest()
            for name in ("config.json", "model.safetensors.index.json")
        },
    }
    llm = LLM(
        model=str(args.model),
        distributed_executor_backend="mp" if record else "uni",
        worker_cls="tools.ds41_tp8.worker." + ("CaptureWorker" if record else "SingleWorker"),
        **SETTINGS,
    )
    try:
        for case in args.cases:
            run_case(llm, args, case, identity)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=15)


if __name__ == "__main__":
    main()
