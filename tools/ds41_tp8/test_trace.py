# SPDX-License-Identifier: Apache-2.0

import json
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from tools.ds41_tp8.run import _parse_args
from tools.ds41_tp8.trace import Trace
from tools.ds41_tp8.verify import verify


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
        self.assertIs(record.exchange("L3/attention/sum", local, lambda: local.mul_(8)), local)
        local.zero_()
        engram = torch.arange(24).reshape(2, 4, 3).transpose(1, 2)
        gathered = torch.cat([engram + rank for rank in range(8)], dim=1)
        expected = gathered.clone()
        record.exchange("input/gather:1", engram, lambda: gathered).zero_()
        self.assertEqual(json.loads(json.dumps(record.finish()))["events"], 2)

        replay = Trace(self.case, "replay")
        reduced = replay.exchange("L3/attention/sum", torch.ones_like(local), _no_collective)
        torch.testing.assert_close(reduced, torch.full_like(local, 8))
        torch.testing.assert_close(replay.exchange("input/gather:1", engram, _no_collective), expected)
        self.assertEqual(replay.finish()["exact_events"], 2)

    def test_failure_precedes_injection_and_does_not_advance(self):
        record = Trace(self.case, "record")
        local = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
        record.exchange("L3/moe/sum", local, lambda: local * 8)
        record.finish()

        replay = Trace(self.case, "replay", rtol=0, atol=0.01)
        for name, value, message in (
            ("L4/attention/sum", local, "expected 'L3/moe/sum'"),
            ("L3/moe/sum", local[None], "shape"),
            ("L3/moe/sum", local.half(), "dtype"),
            ("L3/moe/sum", local + 0.02, "Greatest absolute difference"),
            ("L3/moe/sum", local * float("nan"), "contribution mismatch"),
        ):
            with self.subTest(reason=message), self.assertRaisesRegex(AssertionError, message):
                replay.exchange(name, value, _no_collective)
        output = replay.exchange("L3/moe/sum", local + 0.005, _no_collective)
        torch.testing.assert_close(output, local * 8)
        with self.assertRaisesRegex(AssertionError, "end of trace"):
            replay.exchange("L3/moe/sum", local, _no_collective)
        self.assertEqual(replay.finish()["exact_events"], 0)

    def test_bad_result_is_rejected_before_injection(self):
        local = torch.ones(1, 2, dtype=torch.bfloat16)
        for index, (op, result, reason) in enumerate(
            [
                ("sum", local[:, :1], "Invalid result"),
                ("sum", local.float(), "Invalid result"),
                ("sum", local * float("nan"), "Non-finite"),
                ("gather:1", local.repeat(1, 7), "Invalid result"),
                ("gather:1", local.repeat(1, 8) + 1, "rank-zero slice"),
            ]
        ):
            with self.subTest(op=op, reason=reason):
                directory = self.case / str(index)
                record = Trace(directory, "record")
                record.exchange(op, local, lambda result=result: result)
                record.finish()
                replay = Trace(directory, "replay")
                with self.assertRaisesRegex(ValueError, reason):
                    replay.exchange(op, local, _no_collective)

    def test_verify_rejects_wrong_gather_site_or_shape(self):
        self.case.mkdir()
        manifest = {
            "spec": {"case": "tiny", "inputs": [[1, 2]], "max_tokens": 2},
            "stats": {"mode": "record", "steps": [[2], [1]], "counts": {"sum": 162, "gather:1": 6}, "events": 168},
        }
        (self.case / "case.json").write_text(json.dumps(manifest))
        hidden = torch.zeros(2, 5120, dtype=torch.bfloat16)
        engram = torch.zeros(2, 3, 256, dtype=torch.bfloat16)
        batch = [("step0/input/sum", hidden, hidden)]
        batch.extend([("step0/input/gather:1", engram, engram.repeat(1, 8, 1))] * 2)
        for layer in range(40):
            for part in ("attention", "moe"):
                batch.append((f"step0/L{layer}/{part}/sum", hidden, hidden))
        for site, shape, reason in [
            ("L3/moe", (1, 16160), "Unexpected event"),
            ("logits", (1, 1), "Invalid local tensor"),
            ("logits", (2, 16160), "Invalid local tensor"),
        ]:
            logits = torch.zeros(shape, dtype=torch.bfloat16)
            event = (f"step0/{site}/gather:1", logits, logits.repeat(1, 8))
            with (
                self.subTest(site=site, shape=shape),
                patch("tools.ds41_tp8.verify.events", return_value=batch + [event]),
                self.assertRaisesRegex(ValueError, reason + ".*gather"),
            ):
                verify(self.case)

    def test_record_rejects_empty_relative_and_git_paths_before_startup(self):
        self.case.mkdir()
        (self.case / ".git").touch()
        alias = self.case.parent / "alias"
        alias.symlink_to(self.case, target_is_directory=True)
        for path in ("", "data", str(self.case / "data"), str(alias / "data")):
            argv = ["run", "record", "--model", "/model", "--directory", path]
            with self.subTest(path=path), patch("sys.argv", argv), patch("sys.stderr", new_callable=StringIO) as err:
                with self.assertRaises(SystemExit):
                    _parse_args()
                self.assertIn("outside Git", err.getvalue())

    def test_cross_shard_order_and_incomplete_replay(self):
        record = Trace(self.case, "record")
        with self.assertRaisesRegex(AssertionError, "Empty"):
            record.finish()
        for i in range(129):
            local = torch.tensor([1000 + i])
            record.exchange("logits/gather:0", local, lambda x=local: x.repeat(8))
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
                    replay.exchange("logits/gather:0", torch.tensor([1127]), _no_collective)
            local = torch.tensor([1000 + i])
            torch.testing.assert_close(replay.exchange("logits/gather:0", local, _no_collective), local.repeat(8))
        self.assertEqual(replay.finish()["events"], 129)

    @patch("tools.ds41_tp8.trace._MAX_BYTES", 64)
    def test_large_prefill_batches_flush_before_event_limit(self):
        record = Trace(self.case, "record")
        local = torch.ones(8)
        for _ in range(2):
            record.exchange("sum", local, lambda: local * 8)
        self.assertEqual(record.finish()["shards"], 2)


if __name__ == "__main__":
    unittest.main()
