"""The old updater delivers client.py without the development package."""

import unittest

from tools.build_client import CLIENT, MODULES, render


class ClientBuildTests(unittest.TestCase):
    def test_checked_in_bundle(self):
        source = CLIENT.read_text(encoding="utf-8")
        self.assertEqual(render(source), source)

    def test_refresh_preserves_unmanaged_source(self):
        source = CLIENT.read_text(encoding="utf-8")
        stale = source.replace("ENGRAM_Q4_BLOCK = 128", "ENGRAM_Q4_BLOCK = 1")
        self.assertNotEqual(stale, source)
        self.assertEqual(render(stale + "# local edit\n"), source + "# local edit\n")

    def test_missing_marker_stops_build(self):
        source = CLIENT.read_text(encoding="utf-8")
        with self.assertRaises(ValueError):
            render(source.replace(f"# END GENERATED {MODULES[0]}", ""))
