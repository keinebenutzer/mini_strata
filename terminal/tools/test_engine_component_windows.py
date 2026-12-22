"""windows_amd_cards gets a direct unit test. The 0.2.37 merge produced a chimera of the fork's and upstream's
version that never bound `discrete` - a NameError that only surfaced when a real setup ran on the small card,
because no test ever called the function. These cases pin the shipped contract: discrete Radeon beats an
integrated UMA APU, a lone supported UMA is returned, unsupported adapters are skipped, and every path returns
a list (the chimera class: an unbound local on some branch)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_control import engine_component


def _amd(device: int, name: str = "", vram_gb: float = 0.0) -> dict:
    return {"vendor": "1002", "device": device, "name": name, "vram_gb": vram_gb}


class WindowsAmdCards(unittest.TestCase):
    def test_discrete_beats_uma(self):
        adapters = [_amd(0x1586, "AMD Radeon 8060S (Strix Halo)"),          # UMA gfx1151
                    _amd(0x744C, "AMD Radeon RX 7900 XTX", vram_gb=24.0)]   # discrete gfx1100
        out = engine_component.windows_amd_cards(adapters)
        self.assertEqual([c["arch"] for c in out], ["gfx1100"])

    def test_lone_supported_uma_is_returned(self):
        out = engine_component.windows_amd_cards([_amd(0x1586, "AMD Radeon 8060S Graphics")])
        self.assertEqual([c["arch"] for c in out], ["gfx1151"])

    def test_no_amd_adapter_returns_empty(self):
        out = engine_component.windows_amd_cards([{"vendor": "10de", "device": 0x2684, "name": "RTX 4090"}])
        self.assertEqual(out, [])

    def test_empty_adapter_list_returns_empty(self):
        # the chimera class: an unbound local raised NameError here instead of an empty list
        self.assertEqual(engine_component.windows_amd_cards([]), [])

    def test_unsupported_igpu_id_is_skipped(self):
        # an id in the igpu table with no supported arch and no name/vram evidence: not offered
        self.assertEqual(engine_component.windows_amd_cards([_amd(0x150E, "AMD Radeon Graphics")]), [])

    def test_unknown_id_with_real_vram_counts_as_discrete(self):
        out = engine_component.windows_amd_cards([_amd(0x9999, "AMD Some Future Card", vram_gb=8.0)])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["device"], 0x9999)


if __name__ == "__main__":
    unittest.main()
