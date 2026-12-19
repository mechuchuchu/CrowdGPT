"""Fixed wire and sample traces from the pre-extraction client."""

import json
import struct
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest(f"needs numpy and torch: {exc}")

import client
from crowdgpt_client import dataset


class DatasetContract:
    def setUp(self):
        self.ranges = []
        self.chunks = {
            7: np.arange(40, dtype=np.uint32).tobytes(),
            8: np.arange(100, 112, dtype=np.uint32).tobytes(),
        }
        self.http = mock.Mock(wraps=self.module.requests)
        self.http.head.side_effect = self.head
        self.http.get.side_effect = self.get
        patch = mock.patch.object(self.module, "requests", self.http)
        patch.start()
        self.addCleanup(patch.stop)

    def head(self, url, **kwargs):
        idx = int(url.split("_")[-1].split(".")[0])
        return SimpleNamespace(status_code=200, headers={"content-length": str(len(self.chunks[idx]))})

    def get(self, url, headers, **kwargs):
        if "/fl/task?" in url:
            self.task_headers = headers
            body = json.dumps({"datasetConfig": {"chunkIdx": 8}}).encode()
            return SimpleNamespace(status_code=200, headers={}, content=struct.pack("<I", len(body)) + body)
        idx = int(url.split("_")[-1].split(".")[0])
        start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        self.ranges.append((idx, start, end))
        return SimpleNamespace(content=self.chunks[idx][start : end + 1], raise_for_status=lambda: None)

    def check_batch(self, batch, starts):
        inputs, targets = batch
        self.assertEqual((inputs.dtype, targets.dtype), (torch.long, torch.long))
        self.assertEqual(inputs.tolist(), [list(range(n, n + 3)) for n in starts])
        self.assertEqual(targets.tolist(), [list(range(n + 1, n + 4)) for n in starts])

    def test_cohort_resume_across_a_permutation_boundary(self):
        ds = self.module.StreamingShardDataset("org/data", 7, ss=80, tps=4, slot=5, cohort_mode=True)
        self.assertEqual((ds.off, ds.n), (80, 5))
        self.check_batch(ds.get_batch(2, step=2), [20, 28])
        self.check_batch(ds.get_batch(2), [20, 24])
        self.assertEqual(self.ranges, [(7, 80, 159)])
        self.assertIsNone(ds._pft)

    def test_prefetch_partial_tail_and_next_chunk(self):
        ds = self.make_dataset()
        self.check_batch(ds.get_batch(3, seed=42), [20, 12, 20])
        self.assertTrue(ds.needs_new_subchunk(3))
        ds.advance()
        self.assertEqual((ds.off, ds.steps_used), (96, 0))
        ds.advance()
        self.assertEqual((ds.off, ds.n), (144, 1))
        self.check_batch(ds.get_batch(1, seed=42), [36])
        ds.advance("https://coordinator.invalid")
        self.assertEqual((ds.ci, ds.off), (8, 0))
        self.check_batch(ds.get_batch(3, seed=42), [108, 100, 108])
        self.assertEqual(self.task_headers, {"Authorization": "Bearer sample", "X-Device": "cpu"})
        self.assertEqual(self.ranges, [(7, 48, 95), (7, 96, 143), (7, 144, 159), (8, 0, 47)])

    def make_dataset(self):
        patch = mock.patch.object(self.module, "_hardware_headers", return_value={"X-Device": "cpu"})
        patch.start()
        self.addCleanup(patch.stop)
        return self.module.StreamingShardDataset("org/data", 7, ss=48, tps=4, slot=1, at="sample")


class BundledDataset(DatasetContract, unittest.TestCase):
    module = client


class StandaloneDataset(DatasetContract, unittest.TestCase):
    module = dataset
