# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from tools.ds41_tp8.cases import validate
from tools.ds41_tp8.collectives import Collectives
from tools.ds41_tp8.trace import Trace


def unexpected(*args):
    raise AssertionError("The mock attempted a physical collective")


class TestCollectives(unittest.TestCase):
    def setUp(self):
        self.group = SimpleNamespace(
            rank_in_group=0,
            ranks=[0],
            world_size=1,
            device_communicator=None,
            _all_reduce_out_place=unexpected,
            _all_gather_out_place=unexpected,
            _reduce_scatter_out_place=unexpected,
        )
        self.mock = Collectives(self.group, single=True)
        self.mock.install()
        self.addCleanup(self.mock.close)

    def test_bypass_shapes_and_teardown(self):
        tp = self.group
        self.assertEqual(tp.world_size, 8)
        local = torch.arange(6).view(2, 3)
        tp._all_reduce_out_place(local).zero_()
        self.assertEqual(local[1, 2], 5)
        self.assertEqual(tp._all_gather_out_place(local, -1).shape, (2, 24))
        self.assertEqual(tp._all_gather_out_place(local.unsqueeze(-1), 1).shape, (2, 24, 1))
        with self.assertRaises(RuntimeError):
            tp._reduce_scatter_out_place(local, 0)
        self.mock.close()
        self.assertEqual(tp.world_size, 1)
        self.assertIs(tp._all_reduce_out_place, unexpected)

    def test_in_place_record_to_singleton_replay(self):
        with TemporaryDirectory() as directory:
            trace = Path(directory)
            record = Collectives(None, single=False)
            record.active = True
            record.steps.append([1])
            record.site = "L39/moe"
            record.trace = Trace(trace, "record")
            record._inplace = lambda x: x.add_(17)
            local = torch.ones(1, 5120)
            record.inplace(local)
            self.assertEqual(local[0, 0], 18)
            record.trace.finish()
            self.mock.trace = Trace(trace, "replay")
            # Warmup uses bypass without consuming the first captured event.
            self.group._all_reduce_out_place(local)
            self.mock.active = True
            self.mock.steps.append([1])
            self.mock.site = record.site
            result = self.group._all_reduce_out_place(torch.ones_like(local))
            torch.testing.assert_close(result, local)
            self.mock.trace.finish()

    def test_missing_reduction_and_incorrect_scheduler_steps_fail(self):
        stats = {"counts": {"sum": 162, "gather:1": 6}, "steps": [[7, 15], [1, 1]]}
        validate(stats, (7, 15), 2)
        with self.assertRaises(AssertionError):
            validate(stats, (7, 16), 2)
        stats["counts"]["sum"] -= 1
        with self.assertRaises(AssertionError):
            validate(stats, (7, 15), 2)
