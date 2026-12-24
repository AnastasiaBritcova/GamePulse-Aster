"""Проверяем отказы CI на отдельных примерах без обращения к закрытому тесту."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from gamepulse.cohorts import split_by_time
from gamepulse.data import validate_players
from gamepulse.generate import generate_players
from scripts import check_gate


class GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.players = validate_players(generate_players(500, seed=123))

    def test_partition_blocks_duplicate_player(self):
        groups = split_by_time(self.players)
        check_gate.verify_splits(groups, self.players)
        groups["train"] = pd.concat([groups["train"], groups["validation"].head(1)])
        with self.assertRaisesRegex(ValueError, "пересечения"):
            check_gate.verify_splits(groups, self.players)

    def test_partition_blocks_label_overlap(self):
        groups = split_by_time(self.players)
        groups["train"].loc[:, "first_seen_at"] = (
            groups["validation"].first_seen_at.min() - pd.Timedelta(hours=47)
        )
        with self.assertRaisesRegex(ValueError, "Окно D1"):
            check_gate.verify_splits(groups, self.players)

    def test_missing_case_is_blocked(self):
        with patch.object(check_gate, "check_examples", return_value=[{"passed": True}] * 11):
            with self.assertRaisesRegex(ValueError, "12"):
                check_gate.count_checks(None)

    def test_cli_returns_failure_and_writes_report(self):
        with (TemporaryDirectory() as tmp, patch.object(check_gate, "ROOT", Path(tmp)),
              patch.object(check_gate, "evaluate", side_effect=ValueError("ошибка данных")),
              patch("sys.argv", ["check_gate"]), patch("builtins.print")):
            self.assertEqual(check_gate.main(), 1)
            report = json.loads((Path(tmp) / "artifacts/gate.json").read_text())
            self.assertFalse(report["passed"])
            self.assertIn("ошибка данных", report["reason"])
