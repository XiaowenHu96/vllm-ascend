# SPDX-License-Identifier: Apache-2.0
"""Ordered rank-zero collective snapshots for eager TP8 correctness checks."""

import gc
import json
import math
from collections import deque
from collections.abc import Callable
from pathlib import Path

import torch

# Decode has many small events, whereas one prefill reduction can exceed 40 MiB.
_MAX_EVENTS = 128
_MAX_BYTES = 256 << 20


def _snapshot(tensor: torch.Tensor) -> torch.Tensor:
    # A blocking copy ensures the snapshot precedes any in-place collective.
    return tensor.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)


def validate_pair(name: str, before: torch.Tensor, after: torch.Tensor) -> None:
    """Check saved CPU tensors before the result can enter the model."""
    op = name.rsplit("/", 1)[-1]
    shape = list(before.shape)
    axis = None
    if op.startswith("gather:"):
        axis = int(op.split(":")[1])
        if not 0 <= axis < before.ndim:
            raise ValueError(f"Invalid gather axis at {name}")
        shape[axis] *= 8
    elif op != "sum":
        raise ValueError(f"Unsupported collective at {name}")
    if after.dtype != before.dtype or list(after.shape) != shape:
        raise ValueError(f"Invalid result at {name}: got {after.shape} {after.dtype}, expected {shape} {before.dtype}")
    if not torch.isfinite(before).all() or not torch.isfinite(after).all():
        raise ValueError(f"Non-finite capture at {name}")
    if axis is not None and not torch.equal(before, after.narrow(axis, 0, before.shape[axis])):
        raise ValueError(f"Missing rank-zero slice at {name}")


class Trace:
    """Record one case or validate every local contribution before replaying it."""

    def __init__(self, directory: Path, mode: str, *, rtol: float = 0.01, atol: float = 0.01):
        if not all(math.isfinite(tol) and tol >= 0 for tol in (rtol, atol)):
            raise ValueError("Trace tolerances must be finite and nonnegative")
        self.directory = directory
        self.mode = mode
        self.rtol = rtol
        self.atol = atol
        self._manifest = directory / "trace.json"
        self._events = 0
        self._exact = 0
        self._shards = 0
        self._pending: deque[tuple[str, torch.Tensor, torch.Tensor]] = deque()
        self._bytes = 0
        self._finished = False

        if mode == "record":
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            if self._manifest.exists() or any(directory.glob("trace-*.pt")):
                raise FileExistsError(f"Trace already exists in {directory}")
        elif mode == "replay":
            self._expected = json.loads(self._manifest.read_text())
        else:
            raise ValueError(f"Unrecognized trace mode {mode!r}")

    def _shard_path(self) -> Path:
        return self.directory / f"trace-{self._shards:05d}.pt"

    def _flush(self) -> None:
        if self._pending:
            first = self._events - len(self._pending)
            torch.save((first, list(self._pending)), self._shard_path())
            self._shards += 1
            self._pending.clear()
            self._bytes = 0
            # TODO: Drop this when torch.save no longer holds storage in pickler
            # reference cycles. Otherwise prefill can retain multiple GiB.
            gc.collect(0)

    def _replay(self, name: str, local: torch.Tensor) -> torch.Tensor:
        event = f"event {self._events} ({name})"
        if self._events >= self._expected["events"]:
            raise AssertionError(f"Unexpected {event} after end of trace")
        if not self._pending:
            if self._shards >= self._expected["shards"]:
                raise ValueError(f"Trace ended before {event}")
            first, batch = torch.load(self._shard_path(), map_location="cpu", weights_only=True)
            if first != self._events or not batch:
                raise ValueError(f"Invalid trace shard for {event} at {self._shard_path()}")
            self._pending.extend(batch)
            self._shards += 1

        expected_name, expected, result = self._pending[0]
        if name != expected_name:
            raise AssertionError(f"Unexpected {event}, expected {expected_name!r}")
        if local.shape != expected.shape or local.dtype != expected.dtype:
            raise AssertionError(
                f"{event} local shape/dtype {tuple(local.shape)} {local.dtype}, "
                f"expected {tuple(expected.shape)} {expected.dtype}"
            )
        # Validate the stored pair in its native dtype before any FP32 comparison.
        validate_pair(name, expected, result)
        actual = local.detach().cpu()
        exact = torch.equal(actual, expected)
        if not exact:
            # Compare low-precision outputs in FP32 and check integer data exactly.
            if actual.dtype in (torch.float16, torch.bfloat16):
                actual, expected = actual.float(), expected.float()
            floating = actual.is_floating_point()
            torch.testing.assert_close(
                actual,
                expected,
                rtol=self.rtol if floating else 0,
                atol=self.atol if floating else 0,
                msg=lambda details: f"{event} local contribution mismatch\n{details}",
            )
        output = result.to(local.device)
        self._exact += int(exact)
        self._pending.popleft()
        return output

    def exchange(self, name: str, local: torch.Tensor, compute: Callable[[], torch.Tensor]) -> torch.Tensor:
        """Call the real collective only while recording. A failed check consumes nothing."""
        if self._finished:
            raise RuntimeError("Trace has already finished")
        if self.mode == "record":
            before = _snapshot(local)
            output = compute()
            after = _snapshot(output)
            self._pending.append((name, before, after))
            self._bytes += before.nbytes + after.nbytes
        else:
            output = self._replay(name, local)
        self._events += 1
        if self.mode == "record" and (len(self._pending) >= _MAX_EVENTS or self._bytes >= _MAX_BYTES):
            self._flush()
        return output

    def finish(self) -> dict:
        """Publish a complete trace or require exact consumption of the recording."""
        if not self._events:
            raise AssertionError("Empty collective trace")
        if self.mode == "record":
            self._flush()
        counts = {"events": self._events, "shards": self._shards}
        if self.mode == "record":
            self._manifest.write_text(json.dumps(counts))
        elif self._pending or counts != self._expected:
            raise AssertionError(f"Incomplete replay, consumed {counts} of {self._expected}")
        self._finished = True
        summary = {"mode": self.mode, **counts}
        if self.mode == "replay":
            summary.update(exact_events=self._exact, rtol=self.rtol, atol=self.atol)
        return summary
