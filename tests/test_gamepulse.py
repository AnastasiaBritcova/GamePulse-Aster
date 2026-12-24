"""Проверяем формулы на пяти игроках версии 1.0 и ошибки в CSV."""

import unittest
from pathlib import Path

import pandas as pd

from gamepulse.data import load_players, validate_players
from gamepulse.metrics import calculate

DEMO = Path(__file__).resolve().parents[1] / "data" / "demo.csv"


class MetricsTests(unittest.TestCase):
    def setUp(self):
        players = load_players(DEMO)
        self.group = players.loc[players["game_version"] == "1.0"]

    def test_all_metrics(self):
        expected = {
            "new_players": 5,
            "retention_d1": 2 / 5,
            "retention_d3": 1 / 5,
            "retention_d7": 1 / 5,
            "sessions_per_player": 8 / 5,
            "session_minutes": 80 / 8,
            "minutes_per_player": 80 / 5,
            "multi_session": 3 / 5,
            "started": 4,
            "reach": 4 / 5,
            "completed": 3,
            "completion": 3 / 4,
            "attempts": 7 / 4,
            "first_win": 1 / 4,
            "retry": 2 / 3,
        }
        metrics = calculate(self.group, level=5)
        self.assertEqual(list(metrics), list(expected))
        for key, value in expected.items():
            with self.subTest(metric=key):
                self.assertAlmostEqual(metrics[key].value, value)

    def test_level_selection(self):
        player = self.group.loc[self.group["player_id"] == "p05"]
        self.assertEqual(calculate(player, level=4)["completion"].value, 0)
        self.assertIsNone(calculate(player, level=5)["completion"].value)

    def test_no_first_loss_means_no_retry_rate(self):
        # Первый игрок победил сразу. Повторная попытка ему не нужна.
        metrics = calculate(self.group.iloc[:1])
        self.assertEqual(metrics["first_win"].value, 1)
        self.assertEqual(metrics["retry"].denominator, 0)
        self.assertIsNone(metrics["retry"].value)

    def test_day_seven_has_not_elapsed(self):
        young = self.group.assign(age_hours=120, returned_d7=0)
        metrics = calculate(young)
        self.assertIsNone(metrics["retention_d7"].value)
        self.assertEqual(metrics["retention_d3"].denominator, 5)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.read_csv(DEMO, dtype=str, keep_default_na=False)

    def test_duplicate_player(self):
        with self.assertRaises(ValueError):
            validate_players(pd.concat([self.raw, self.raw.iloc[:1]], ignore_index=True))

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            validate_players(self.raw.drop(columns=["game_version"]))

    def test_invalid_values(self):
        for column, value in [("sessions_24h", "-1"), ("first_seen_at", "oops"),
                              ("l5_attempts", "0"), ("returned_d1", "2")]:
            with self.subTest(column=column), self.assertRaises(ValueError):
                raw = self.raw.copy()
                raw.loc[0, column] = value
                validate_players(raw)

    def test_incomplete_windows_and_exact_boundaries(self):
        row = self.raw.iloc[:1].copy()
        start = pd.Timestamp(row.loc[0, "first_seen_at"])
        for hours in (23, 24, 47, 48, 95, 96, 191, 192):
            with self.subTest(hours=hours):
                row.loc[0, "data_until"] = (start + pd.Timedelta(hours=hours)).isoformat()
                for day, end in [(1, 48), (3, 96), (7, 192)]:
                    row.loc[0, f"returned_d{day}"] = "1" if hours >= end else ""
                scores = calculate(validate_players(row))
                self.assertEqual(scores["new_players"].value, 1)
                self.assertEqual(scores["reach"].value, 1 if hours >= 24 else None)
                self.assertEqual(scores["retention_d1"].value, 1 if hours >= 48 else None)
                self.assertEqual(scores["retention_d3"].value, 1 if hours >= 96 else None)
                self.assertEqual(scores["retention_d7"].value, 1 if hours >= 192 else None)

    def test_completed_window_requires_flag(self):
        self.raw.loc[0, "returned_d1"] = ""
        with self.assertRaises(ValueError):
            validate_players(self.raw)

    def test_open_attempt_is_not_a_loss(self):
        result = calculate(validate_players(self.raw.iloc[5:]))
        self.assertEqual(result["completion"].value, 2 / 4)
        self.assertEqual(result["retry"].denominator, 2)
        self.assertEqual(result["retry"].numerator, 1)
