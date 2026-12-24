"""На этих данных тестируем код. Настоящая отложенная выборка не открывается."""

import json
import unittest
from collections import Counter

import numpy as np

from gamepulse.cohorts import TARGET
from gamepulse.data import validate_players
from gamepulse.generate import generate_players
from gamepulse.model import CASES, FEATURES, check_examples, make_model, predict_one, validate_input
from gamepulse.train import choose, passes_final, scores


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        players = validate_players(generate_players(400, seed=99))
        cls.train = players.loc[players.age_hours.ge(48)]
        cls.cases = [json.loads(line) for line in CASES.read_text().splitlines()]

    def test_cases(self):
        self.assertEqual(len({case["id"] for case in self.cases}), 12)
        self.assertEqual(Counter(c["category"] for c in self.cases),
                         {"normal": 6, "boundary": 3, "invalid": 3})
        for key, cols in FEATURES.items():
            with self.subTest(key=key):
                model = make_model(key).fit(self.train[list(cols)], self.train[TARGET].astype(int))
                self.assertTrue(all(c["passed"] for c in check_examples(model)))
                self.assertEqual(tuple(model.feature_names_in_), cols)
                self.assertTrue(0 <= predict_one(model, self.cases[0]["input"]) <= 1)

    def test_invalid_fields(self):
        for patch in ({"levels_completed": 11}, {"bought_moves": 1, "losses": 0},
                      {"inactive_seconds": 86400}, {"first_session_seconds": 0}, {"sessions_24h": True},
                      {"returned_d1": 1}, {"play_seconds_24h": 86401}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate_input({**self.cases[0]["input"], **patch})

    def test_hint_count_is_bounded_by_attempts(self):
        row = self.cases[0]["input"]
        validate_input({**row, "hints_used": 1})
        for count in (2, 40):
            with self.assertRaisesRegex(ValueError, "подсказкой"):
                validate_input({**row, "hints_used": count})

    def test_brier_arithmetic(self):
        row = scores(np.array([0, 1]), np.array([0.1, 0.7]), 0.5)
        self.assertAlmostEqual(row["brier"], 0.05)
        self.assertAlmostEqual(row["constant_brier"], 0.25)
        with self.assertRaises(ValueError):
            scores(np.array([0, 1]), np.array([0, np.nan]), 0.5)

    def test_validation_gate(self):
        a = {"checks_passed": 12, "brier": .18, "constant_brier": .21}
        b = dict(a, brier=.17)
        self.assertEqual(choose({"A": a, "B": b}), "B")
        self.assertEqual(choose({"B": a, "A": a}), "A")
        self.assertEqual(choose({"A": a, "B": dict(b, checks_passed=11)}), "A")
        self.assertIsNone(choose({"A": dict(a, brier=.21), "B": dict(b, brier=.24)}))

    def test_final_gate(self):
        self.assertTrue(passes_final({"brier": .18, "constant_brier": .22}, .21))
        self.assertFalse(passes_final({"brier": .21, "constant_brier": .22}, .21))
        self.assertFalse(passes_final({"brier": .20, "constant_brier": .19}, .21))
