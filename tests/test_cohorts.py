"""Границы выборок, зрелость D1 и отсутствие утечки в признаках."""

import unittest

import pandas as pd

from gamepulse.cohorts import FEATURES_A, FEATURES_B, TARGET, split_by_time
from gamepulse.data import validate_players
from gamepulse.generate import generate_players


class CohortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = validate_players(generate_players(n=2500, seed=103))
        cls.groups = split_by_time(cls.data)

    def test_partition(self):
        ids = pd.concat(self.groups.values()).player_id
        self.assertTrue(ids.is_unique)
        self.assertEqual(set(ids), set(self.data.player_id))
        self.assertTrue(all(len(g) for g in self.groups.values()))

    def test_maturity(self):
        for name in ("train", "validation", "test"):
            group = self.groups[name]
            self.assertTrue(group.age_hours.ge(48).all())
            self.assertEqual(set(group[TARGET]), {0, 1})
        fresh = self.groups["predict"]
        self.assertTrue(fresh[TARGET].isna().all())
        self.assertTrue(fresh.age_hours.between(24, 48, inclusive="left").all())
        self.assertTrue(self.groups["early"].age_hours.lt(24).all())

    def test_target_available_before_next_period(self):
        for left, right in [("train", "validation"), ("validation", "test")]:
            latest_outcome = self.groups[left].first_seen_at.max() + pd.Timedelta(hours=48)
            self.assertLess(latest_outcome, self.groups[right].first_seen_at.min())

    def test_cutoffs(self):
        days = ["10-31", "11-01", "11-02", "11-03", "11-16", "11-17", "11-18",
                "11-19", "11-29", "11-30"]
        dates = pd.Series(pd.to_datetime(["2026-" + d for d in days], utc=True))
        hours = (pd.Timestamp("2026-12-01", tz="UTC") - dates).dt.total_seconds() / 3600
        df = pd.DataFrame({"first_seen_at": dates, "age_hours": hours,
                           TARGET: pd.Series(0, index=dates.index).where(hours >= 48)})
        result = split_by_time(df)
        self.assertEqual({key: list(g.index) for key, g in result.items()}, {
            "train": [0], "gap": [1, 2, 5, 6], "validation": [3, 4],
            "test": [7, 8], "predict": [9], "early": [],
        })

    def test_only_first_day_inputs(self):
        self.assertEqual(FEATURES_A, ("sessions_24h", "play_seconds_24h", "first_session_seconds", "inactive_seconds"))
        self.assertEqual(set(FEATURES_B), {*FEATURES_A, "levels_completed", "losses", "unfinished_attempts", "hints_used", "invited_by_friend", "bought_moves"})
        self.assertFalse(self.data[list(FEATURES_B)].isna().any().any())
