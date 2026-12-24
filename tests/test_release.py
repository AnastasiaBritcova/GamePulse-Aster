"""Проверка допуска без изменения реального реестра."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from gamepulse.release import champion, require_approval
from gamepulse.train import sha, write_json


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        models = self.folder / "models" / self.folder.name
        (models / "final").mkdir(parents=True)
        self.test_csv = models / "final" / "test.csv"
        self.test_csv.write_text("player_id,actual_d1,p_d1\np1,1,0.6\n")
        selection = models / "selection.json"
        write_json(selection, {"brier_limit": 0.225})
        self.data = {"scenario": "normal", "passed": True, "limit": 0.225,
                     "test_sha256": sha(self.test_csv),
                     "result": {"passed": True, "brier": 0.18, "constant_brier": 0.22,
                                "selection_sha256": sha(selection)}}
        self.path = self.folder / "decision.json"
        write_json(self.path, self.data)

    def test_missing_alias_is_allowed_on_first_run(self):
        client = Mock()
        client.get_registered_model.return_value.aliases = {"candidate": "1"}
        self.assertIsNone(champion(client))
        client.get_registered_model.return_value.aliases["champion"] = "2"
        self.assertEqual(champion(client), "2")

    def test_approval(self):
        self.assertEqual(require_approval(self.folder)["brier"], 0.18)

    def test_blocked_or_control_never_publishes(self):
        for change in [{"passed": False}, {"scenario": "constant"}, {"limit": 0.9}]:
            write_json(self.path, {**self.data, **change})
            with self.subTest(change=change), self.assertRaises(ValueError):
                require_approval(self.folder)

    def test_equal_to_baseline_is_blocked(self):
        self.data["result"]["brier"] = self.data["result"]["constant_brier"]
        write_json(self.path, self.data)
        with self.assertRaises(ValueError):
            require_approval(self.folder)

    def test_changed_predictions_are_blocked(self):
        self.test_csv.write_text("changed")
        with self.assertRaises(ValueError):
            require_approval(self.folder)


class RollbackTests(unittest.TestCase):
    def test_failed_smoke_restores_previous_champion_and_prediction(self):
        from scripts.check_rollback import check_rollback

        result = check_rollback()
        self.assertEqual([result[f"snapshot_{stage}"] for stage in ("before", "during", "after")],
                         [2, 3, 2])
        self.assertNotEqual(result["injected_p_d1"], result["expected_p_d1"])
        self.assertAlmostEqual(result["restored_p_d1"], result["expected_p_d1"], places=6)
        self.assertFalse(result["release_json_created"])

    def test_failed_first_smoke_leaves_no_champion(self):
        from scripts.check_rollback import check_rollback

        result = check_rollback(None)
        self.assertIsNone(result["snapshot_before"])
        self.assertEqual(result["snapshot_during"], 3)
        self.assertIsNone(result["snapshot_after"])
        self.assertIsNone(result["restored_p_d1"])
        self.assertFalse(result["release_json_created"])
