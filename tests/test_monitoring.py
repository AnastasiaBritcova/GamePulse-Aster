"""Контроль порогов, отложенных меток и потока /predict."""

import unittest

import pandas as pd

from gamepulse.monitoring import Traffic, quality_window
from gamepulse.cohorts import TARGET
from scripts.check_monitoring import evaluate


class TrafficTests(unittest.TestCase):
    def test_empty_and_ignored_latency(self):
        meter = Traffic()
        self.assertIsNone(meter.snapshot()["p95_ms"])
        meter.add(422, 980)
        meter.add(200, 1.5)
        self.assertEqual(meter.snapshot()["p95_ms"], 1.5)
        self.assertFalse(meter.snapshot()["alerts"])

    def test_alerts_and_recovery(self):
        meter = Traffic()
        for index in range(100):
            meter.add(500 if index < 2 else 400 if index < 8 else 200, 150)
        self.assertEqual(meter.snapshot()["alerts"], ["5xx", "4xx"])
        for _ in range(100):
            meter.add(200, 150)
        self.assertEqual(meter.snapshot()["alerts"], ["p95"])
        for _ in range(100):
            meter.add(200, 20)
        self.assertFalse(meter.snapshot()["alerts"])
        self.assertEqual(meter.snapshot()["ok"], 100)

    def test_exact_service_thresholds(self):
        meter = Traffic()
        for _ in range(2):
            for code in [500]+[422]*5+[200]*94:
                meter.add(code, 100)
        self.assertEqual(meter.snapshot()["alerts"], [])


class DelayedQualityTests(unittest.TestCase):
    def setUp(self):
        self.labels = pd.DataFrame({
            "player_id": ["a", "a", "b", "c", "d"], "request_id": [0, 1, 2, 3, 4],
            "first_seen_at": [1, 1, 2, 3, 4], "age_hours": [72, 72, 48, 47, 49],
            TARGET: [0, 0, 1, 1, None],
        })
        self.pred = pd.DataFrame({"request_id": [0, 1, 2, 3, 4], "p_d1": [1., 0., 1., 0., .9]})

    def test_no_missing_or_immature_labels_or_double_counting(self):
        self.assertEqual(quality_window(self.pred, self.labels), {"n":2, "brier":None, "status":"pending"})
        result = quality_window(self.pred.iloc[::-1], self.labels, size=2)
        self.assertEqual(result["brier"], 0.)
        self.assertEqual(result["status"], "ok")

    def test_duplicate_join_is_rejected(self):
        with self.assertRaises(ValueError):
            quality_window(pd.concat([self.pred, self.pred]), self.labels)

    def test_invalid_score_is_rejected(self):
        self.pred.loc[1, "p_d1"] = float("inf")
        with self.assertRaises(ValueError):
            quality_window(self.pred, self.labels)

    def test_no_gain_vs_constant_is_enough_for_an_alert(self):
        self.labels[TARGET] = 0
        self.pred.p_d1 = .4
        self.assertEqual(quality_window(self.pred, self.labels, size=2)["reasons"], ["baseline"])

    def test_replay_both_snapshots(self):
        report = evaluate()
        for item in report["checks"]:
            quality = item["quality"]
            self.assertEqual(quality["normal"], quality["restored"])
            self.assertAlmostEqual(quality["normal"]["brier"], .172952, places=6)
            self.assertAlmostEqual(quality["degraded"]["brier"], .305464, places=6)
            self.assertEqual(quality["degraded"]["reasons"], ["limit", "baseline"])
