# SPDX-License-Identifier: Apache-2.0

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from tools.ds41_tp8.trace import Trace


def _no_collective() -> torch.Tensor:
    raise AssertionError("Replay invoked a real collective")


class TestTrace(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.case = Path(temp.name) / "case"

    def test_snapshot_before_in_place_reduction_and_after_gather(self):
        record = Trace(self.case, "record")
        local = torch.ones(8, 5120, dtype=torch.bfloat16)
        self.assertIs(record.exchange("L3.attn", local, lambda: local.mul_(8)), local)
        local.zero_()
        engram = torch.arange(24).reshape(2, 4, 3).transpose(1, 2)
        gathered = torch.cat([engram + rank for rank in range(8)], dim=1)
        expected = gathered.clone()
        record.exchange("engram", engram, lambda: gathered).zero_()
        self.assertEqual(json.loads(json.dumps(record.finish()))["events"], 2)

        replay = Trace(self.case, "replay")
        reduced = replay.exchange("L3.attn", torch.ones_like(local), _no_collective)
        torch.testing.assert_close(reduced, torch.full_like(local, 8))
        torch.testing.assert_close(replay.exchange("engram", engram, _no_collective), expected)
        self.assertEqual(replay.finish()["exact_events"], 2)

    def test_failure_precedes_injection_and_does_not_advance(self):
        record = Trace(self.case, "record")
        local = torch.tensor([1.0, 2.0])
        record.exchange("L3.moe", local, lambda: local * 8)
        record.finish()

        replay = Trace(self.case, "replay", rtol=0, atol=0.01)
        for name, value, message in (
            ("L4.attn", local, "expected 'L3.moe'"),
            ("L3.moe", local[None], "shape"),
            ("L3.moe", local.half(), "dtype"),
            ("L3.moe", local + 0.02, "Greatest absolute difference"),
            ("L3.moe", local * float("nan"), "contribution mismatch"),
        ):
            with self.subTest(reason=message), self.assertRaisesRegex(AssertionError, message):
                replay.exchange(name, value, _no_collective)
        output = replay.exchange("L3.moe", local + 0.005, _no_collective)
        torch.testing.assert_close(output, local * 8)
        with self.assertRaisesRegex(AssertionError, "end of trace"):
            replay.exchange("L3.moe", local, _no_collective)
        self.assertEqual(replay.finish()["exact_events"], 0)

    def test_cross_shard_order_and_incomplete_replay(self):
        record = Trace(self.case, "record")
        with self.assertRaisesRegex(AssertionError, "Empty"):
            record.finish()
        for i in range(129):
            local = torch.tensor([1000 + i])
            record.exchange("logits", local, lambda x=local: x.repeat(8))
        with self.assertRaises(FileNotFoundError):
            Trace(self.case, "replay")
        self.assertEqual(record.finish()["shards"], 2)
        with self.assertRaises(FileExistsError):
            Trace(self.case, "record")

        replay = Trace(self.case, "replay")
        for i in range(129):
            if i == 128:
                with self.assertRaisesRegex(AssertionError, "Incomplete replay"):
                    replay.finish()
                with self.assertRaisesRegex(AssertionError, "event 128"):
                    replay.exchange("logits", torch.tensor([1127]), _no_collective)
            local = torch.tensor([1000 + i])
            torch.testing.assert_close(replay.exchange("logits", local, _no_collective), local.repeat(8))
        self.assertEqual(replay.finish()["events"], 129)

    @patch("tools.ds41_tp8.trace._MAX_BYTES", 64)
    def test_large_prefill_batches_flush_before_event_limit(self):
        record = Trace(self.case, "record")
        local = torch.ones(8)
        for _ in range(2):
            record.exchange("all_reduce", local, lambda: local * 8)
        self.assertEqual(record.finish()["shards"], 2)


if __name__ == "__main__":
    unittest.main()
