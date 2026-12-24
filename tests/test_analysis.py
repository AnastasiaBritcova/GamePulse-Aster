"""Проверки разбора вероятностей без подбора модели на отложенном тесте."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from gamepulse.cohorts import TARGET
from scripts import analyze_errors as analysis


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({
            "player_id": list("abcdef"),
            TARGET: [1, 0, 0, 1, 1, 0],
            "sessions_24h": 1, "play_seconds_24h": 600,
            "first_session_seconds": 600, "inactive_seconds": 85800, "levels_completed": 0,
            "losses": 1, "unfinished_attempts": 0, "hints_used": 0,
            "invited_by_friend": 0, "bought_moves": 0,
        })
        self.p = [0, .2, .4, .6, .8, 1]

    def test_extremes_bins_and_group_sizes(self):
        errors, bands, summary = analysis.analyze(self.rows, self.p)
        self.assertEqual(errors.player_id.tolist(), ["a", "f"])
        self.assertEqual(bands.n.tolist(), [1, 1, 1, 1, 2])
        self.assertAlmostEqual(bands.iloc[-1].mean_probability, .9)
        self.assertEqual(bands.iloc[-1].observed_d1, .5)
        self.assertEqual(summary["by_levels_completed"][0]["n"], 6)
        self.assertAlmostEqual(summary["weighted_absolute_calibration_gap"], 2.8 / 6)

    def test_empty_bins_are_not_measured_as_zero(self):
        _, bands, summary = analysis.analyze(self.rows, [.5] * 6)
        self.assertEqual(bands.n.tolist(), [0, 0, 6, 0, 0])
        self.assertTrue(bands.loc[bands.n == 0, "observed_d1"].isna().all())
        self.assertEqual(summary["weighted_absolute_calibration_gap"], 0)

    def test_missing_labels_and_invalid_predictions(self):
        for invalid in [self.p[:-1], [float("nan")] * 6, [1.1] * 6, [-.5] * 6]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                analysis.analyze(self.rows, invalid)
        self.rows.loc[0, TARGET] = None
        with self.assertRaises(ValueError):
            analysis.analyze(self.rows, self.p)

    def test_csv_comparison_tolerates_rounding_but_blocks_changed_data(self):
        table, _, _ = analysis.analyze(self.rows, self.p)
        with tempfile.TemporaryDirectory() as folder:
            reference = Path(folder) / "errors.csv"
            table.to_csv(reference, index=False)
            table.loc[0, "p_d1"] += 1e-10
            analysis.verify_csv(table, reference)
            for column, value in [("p_d1", .01), ("actual_d1", 0), ("player_id", "x")]:
                changed = table.copy()
                changed.loc[0, column] = value
                with self.subTest(column=column), self.assertRaisesRegex(ValueError, "errors.csv"):
                    analysis.verify_csv(changed, reference)

    def test_failure_never_leaves_a_stale_success_report(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(analysis, "OUT", Path(folder)):
            report = analysis.OUT / "summary.json"
            report.write_text(json.dumps({"references_match": True}))
            with patch.object(analysis, "reproduce", side_effect=ValueError("ошибка сверки")):
                with self.assertRaisesRegex(SystemExit, "ошибка сверки"):
                    analysis.main()
            self.assertFalse(report.exists())
