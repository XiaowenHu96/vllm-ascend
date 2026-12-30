# SPDX-License-Identifier: Apache-2.0
"""Audit a local capture with CPU PyTorch. No checkpoint or vLLM installation needed."""

import argparse
import json
from pathlib import Path

import torch

from .cases import CASES, validate
from .trace import validate_pair


def events(directory):
    trace = json.loads((directory / "trace.json").read_text())
    consumed = 0
    for index in range(trace["shards"]):
        shard = directory / f"trace-{index:05d}.pt"
        first, batch = torch.load(shard, map_location="cpu", weights_only=True)
        if first != consumed or not batch:
            raise ValueError(f"Missing or reordered events in {shard}")
        yield from batch
        consumed += len(batch)
    if consumed != trace["events"]:
        raise ValueError(f"Found {consumed} events, expected {trace['events']}")


def _expected_step(step, sizes):
    # Flash-1214 gathers both Engram tables before entering its 40 decoder layers.
    tokens = sum(sizes)
    yield f"step{step}/input/sum", (tokens, 5120)
    for _ in range(2):
        yield f"step{step}/input/gather:1", (tokens, 3, 256)
    for layer in range(40):
        for part in ("attention", "moe"):
            yield f"step{step}/L{layer}/{part}/sum", (tokens, 5120)
    # Only the last token of each request contributes a row of logits.
    yield f"step{step}/logits/gather:1", (len(sizes), 16160)


def verify(directory):
    case = json.loads((directory / "case.json").read_text())
    spec, stats = case["spec"], case["stats"]
    lengths = CASES[spec["case"]]
    if tuple(map(len, spec["inputs"])) != lengths or stats["mode"] != "record":
        raise ValueError("Unexpected inputs or capture mode")
    validate(stats, lengths, spec["max_tokens"])
    stream = iter(events(directory))
    for step, sizes in enumerate(stats["steps"]):
        for expected, shape in _expected_step(step, sizes):
            item = next(stream, None)
            if item is None:
                raise ValueError(f"Missing event {expected}")
            name, before, after = item
            if name != expected:
                raise ValueError(f"Unexpected event {name}, expected {expected}")
            if before.shape != shape or before.dtype != torch.bfloat16:
                raise ValueError(
                    f"Invalid local tensor at {name}: got {before.shape} {before.dtype}, expected {shape} BF16"
                )
            validate_pair(name, before, after)
    if next(stream, None) is not None or stats["events"] != len(stats["steps"]) * 84:
        raise ValueError("Unexpected trace length")
    return {"case": spec["case"], "prompt_lengths": lengths, "events": stats["events"], "steps": len(stats["steps"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    args = parser.parse_args()
    for case in args.cases:
        print(json.dumps(verify(args.directory / case)), flush=True)


if __name__ == "__main__":
    main()
