#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Small dependency-free rule tests for CI and local smoke checks."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rc_cuts import kept_segments
from rc_rules import Config, detect_fillers, detect_repeats, detect_self_correction


def token(text, norm, start, end, island=0):
    return {
        "text": text,
        "norm": norm,
        "s": start,
        "e": end,
        "island": island,
    }


class RuleTests(unittest.TestCase):
    def test_hard_filler_is_auto_selected(self):
        cuts = detect_fillers(
            [token("嗯", "嗯", 1.0, 1.2)],
            Config(filler_mode="strict"),
        )
        self.assertEqual(len(cuts), 1)
        self.assertEqual(cuts[0].tier, "auto")
        self.assertEqual(cuts[0].kind, "filler")

    def test_adjacent_phrase_repeat_is_detected(self):
        tokens = [
            token("今天", "今天", 0.0, 0.4),
            token("上午", "上午", 0.4, 0.8),
            token("今天", "今天", 0.8, 1.2),
            token("上午", "上午", 1.2, 1.6),
        ]
        cuts = detect_repeats(tokens, Config())
        self.assertEqual(len(cuts), 1)
        self.assertEqual(cuts[0].tier, "auto")
        self.assertAlmostEqual(cuts[0].start, 0.8)

    def test_self_correction_removes_material_before_marker(self):
        tokens = [
            token("今天", "今天", 0.0, 0.4),
            token("我们", "我们", 0.4, 0.8),
            token("不对", "不对", 0.8, 1.1),
        ]
        cuts = detect_self_correction(tokens, Config())
        self.assertEqual(len(cuts), 1)
        self.assertAlmostEqual(cuts[0].start, 0.0)
        self.assertAlmostEqual(cuts[0].end, 1.1)

    def test_kept_segments_returns_complement_of_selected_cuts(self):
        cuts = [
            {"start": 1.0, "end": 2.0, "selected": True},
            {"start": 3.0, "end": 4.0, "selected": False},
        ]
        selected, kept = kept_segments(cuts, total=5.0)
        self.assertEqual(len(selected), 1)
        self.assertEqual(kept, [(0, 1.0), (2.0, 5.0)])


if __name__ == "__main__":
    unittest.main()
