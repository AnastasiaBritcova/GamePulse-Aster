"""Проверяем синтетические когорты и сценарий изменения пятого уровня."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from gamepulse.data import FIELDS, load_players, validate_players
from gamepulse.generate import comparison_cohorts, generate_players, save_csv
from gamepulse.metrics import calculate


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = generate_players(n=10_000, seed=42)
        cls.players = validate_players(cls.raw)

    def test_seed(self):
        sample = generate_players(n=200, seed=42)
        pd.testing.assert_frame_equal(sample, generate_players(n=200, seed=42))
        self.assertFalse(sample.equals(generate_players(n=200, seed=43)))

    def test_schema_and_size(self):
        self.assertEqual(list(self.raw.columns), FIELDS)
        self.assertEqual(len(self.raw), 10_000)
        self.assertTrue(self.players.player_id.is_unique)

    def test_dates_and_versions(self):
        start = pd.Timestamp("2026-09-01", tz="UTC")
        release = pd.Timestamp("2026-10-13", tz="UTC")
        cutoff = pd.Timestamp("2026-12-01", tz="UTC")
        dates = self.players.first_seen_at
        self.assertTrue(dates.between(start, cutoff, inclusive="left").all())
        self.assertTrue(self.players.data_until.eq(cutoff).all())
        versions = self.players.game_version
        self.assertEqual(set(versions), {"1.0", "1.1"})
        self.assertTrue(versions[dates < release].eq("1.0").all())
        self.assertTrue(versions[dates >= release].eq("1.1").all())

    def test_level_order(self):
        started_five = self.players.l5_attempts > 0
        self.assertTrue(started_five.any())
        self.assertTrue(self.players.loc[started_five, "l4_completed"].eq(1).all())

    def test_all_levels_and_purchase_rules(self):
        profiles = self.players
        self.assertEqual(set(profiles.levels_completed), set(range(11)))
        self.assertTrue(profiles.loc[profiles.bought_moves == 1, "losses"].gt(0).all())
        self.assertTrue(profiles.bought_moves.any())
        for n in range(2, 11):
            started = profiles[f"l{n}_attempts"].gt(0)
            self.assertTrue(profiles.loc[started, f"l{n-1}_completed"].eq(1).all())
            subset = profiles[profiles.game_version == "1.1"]
            self.assertEqual(len(calculate(subset, n)), 15)

    def test_retention_windows(self):
        age = self.players.age_hours
        self.assertTrue((age < 24).any())
        self.assertTrue(age.between(24, 48, inclusive="left").any())
        for day, end in [(1, 48), (3, 96), (7, 192)]:
            with self.subTest(day=day):
                flags = self.raw[f"returned_d{day}"].reset_index(drop=True)
                self.assertTrue(flags[age < end].eq("").fillna(False).all())
                self.assertTrue(flags[age >= end].isin(["0", "1"]).all())

    def test_level_five_is_harder_after_release(self):
        groups = comparison_cohorts(self.players).groupby("game_version")
        before = calculate(groups.get_group("1.0"), level=5)
        after = calculate(groups.get_group("1.1"), level=5)
        self.assertLess(after["completion"].value, before["completion"].value)
        self.assertGreater(after["attempts"].value, before["attempts"].value)

    def test_same_duration_and_complete_followup(self):
        cohort = comparison_cohorts(self.players)
        self.assertTrue(cohort.age_hours.ge(192).all())
        for version, group in cohort.groupby("game_version"):
            with self.subTest(version=version):
                self.assertEqual(group.first_seen_at.dt.normalize().nunique(), 35)
                self.assertEqual(len(calculate(group)), 15)

    def test_observation_and_progression(self):
        for field, bad_value in [("play_seconds_24h", 86400), ("l4_completed", 0)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                if field == "l4_completed":
                    sample = self.raw[self.raw.l5_attempts > 0].head(1).copy()
                    sample["l4_first_result"] = "loss"
                else:
                    sample = self.raw.tail(1).copy()
                sample[field] = bad_value
                validate_players(sample)

    def test_csv_round_trip_and_overwrite_protection(self):
        sample = generate_players(100)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "players.csv"
            save_csv(sample, path)
            save_csv(generate_players(100), path)
            with self.assertRaises(FileExistsError):
                save_csv(generate_players(100, seed=7), path)
            pd.testing.assert_frame_equal(load_players(path), validate_players(sample))

    def test_empty_set_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_players(0)
