"""Check the standalone modules without starting the desktop or training stack."""

import ast
import unittest

from crowdgpt_client import task_meta
from crowdgpt_client.hardware import devices
from tools.build_client import CLIENT, PROBE, ROOT


class ClientModulesTests(unittest.TestCase):
    def test_child_script_matches_bundle(self):
        tree = ast.parse(CLIENT.read_text(encoding="utf-8"))
        assignment, = [n for n in tree.body if isinstance(n, ast.Assign)
                       and any(getattr(t, "id", None) == "_HW_PROBE_SRC" for t in n.targets)]
        self.assertEqual(ast.literal_eval(assignment.value).strip(),
                         (ROOT / PROBE).read_text(encoding="utf-8").strip())

    def test_gpu_selection(self):
        self.assertEqual(devices._parse_gpus_spec("2,0,2"), [2, 0])
        self.assertTrue(devices._rocm_arch_supported("gfx90a:xnack-", ["gfx90a"]))
        self.assertFalse(devices._rocm_arch_supported("gfx90a", ["gfx1100"]))
        self.assertEqual(len(devices._gpu_worker_id("a" * 60, "cuda:2")), 32)

    def test_task_codec_is_scoped_to_caller(self):
        codec = {}
        def parse(meta):
            return task_meta.parse_task_meta(meta, lambda *_: None, max_seq_len=512, server_codec=codec)

        result = parse({"taskId": "abc", "globalStep": 3, "crossCheck": {
            "enabled": True, "targetDeltaCodec": " SPARSE ", "targetSparseFrac": 0.125}})
        self.assertEqual(result, ("abc", 3, 512, False, None, None, None, None, None, "any"))
        self.assertEqual(codec, {"codec": "sparse", "frac": 0.125, "engram_codec": None})
        parse({})
        self.assertEqual(codec, {"codec": None, "frac": None, "engram_codec": None})
