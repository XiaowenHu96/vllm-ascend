# SPDX-License-Identifier: Apache-2.0
"""Audit a local capture with CPU PyTorch. No checkpoint or vLLM installation needed."""

import argparse
import json
from pathlib import Path

import torch

from .cases import CASES, validate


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


def verify(directory):
    case = json.loads((directory / "case.json").read_text())
    spec, stats = case["spec"], case["stats"]
    lengths = CASES[spec["case"]]
    if tuple(map(len, spec["inputs"])) != lengths or stats["mode"] != "record":
        raise ValueError("Unexpected inputs or capture mode")
    validate(stats, lengths, spec["max_tokens"])
    stream = iter(events(directory))
    for step, sizes in enumerate(stats["steps"]):
        reductions = ["input"] + [f"L{i}/{part}" for i in range(40) for part in ("attention", "moe")]
        gathers = []
        for _ in range(84):
            name, before, after = next(stream)
            prefix, site = name.split("/", 1)
            site, op = site.rsplit("/", 1)
            if prefix != f"step{step}" or before.dtype != after.dtype:
                raise ValueError(f"Step or dtype mismatch in {name}")
            if op == "sum":
                if site != reductions.pop(0) or before.shape != after.shape or before.shape != (sum(sizes), 5120):
                    raise ValueError(f"Unexpected reduction {name}, {before.shape} -> {after.shape}")
                if not torch.isfinite(before).all() or not torch.isfinite(after).all():
                    raise ValueError(f"Non-finite activation at {name}")
            elif op == "gather:1":
                if after.shape[1] != 8 * before.shape[1] or not torch.equal(before, after[:, : before.shape[1]]):
                    raise ValueError(f"Missing rank-zero columns at {name}")
                gathers.append(before.ndim)
            else:
                raise ValueError(f"Unsupported event {name}")
        if reductions or gathers != [3, 3, 2]:
            raise ValueError(f"Unexpected coverage at step {step}, missing {reductions}, gather ranks {gathers}")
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
