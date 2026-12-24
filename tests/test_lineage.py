"""Независимые копии исходных отчётов заменяют живой сервис и MLflow в этих тестах."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from scripts import check_lineage as lineage


class LineageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for path in ("eval", "serving", "reports/airflow", "reports/service"):
            shutil.copytree(lineage.ROOT / path, self.root / path,
                            ignore=shutil.ignore_patterns("*.pdf", "*.mp4"))
        service = self.root / "artifacts/service"
        service.mkdir(parents=True)
        archive = self.root / "reports/service"
        shutil.copyfile(archive / "gate.json", service.parent / "gate.json")
        self.requests = service / "requests.jsonl"
        self.summary = service / "summary.json"
        for path in (self.requests, self.summary):
            shutil.copyfile(archive / path.name, path)

    def update(self, path, *keys, value):
        data = lineage.read(path)
        node = data
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = value
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_clean_checkout_without_git_or_database(self):
        report = lineage.verify(self.root)
        self.assertTrue(report["passed"])
        self.assertEqual([r["model_version"] for r in report["phases"]], [3, 2, 3])
        self.assertEqual(len({r["request_id"] for r in report["phases"]}), 3)

    def test_mismatched_baseline_run(self):
        self.update(self.root / "reports/airflow/runs.json", 2, "mlflow", "Baseline", value="0"*32)
        with self.assertRaisesRegex(ValueError, "Baseline"):
            lineage.verify(self.root)

    def test_wrong_training_revision(self):
        self.update(self.root / "reports/airflow/runs.json", 0, "git_ref", value="0"*40)
        with self.assertRaisesRegex(ValueError, "git_ref"):
            lineage.verify(self.root)

    def test_wrong_release_tag(self):
        self.update(self.root / "reports/service/selection-v3.json", "git_ref", value="refs/tags/unknown")
        with self.assertRaisesRegex(ValueError, "git_ref"):
            lineage.verify(self.root)

    def test_changed_eval(self):
        (self.root / "eval/ml_cases.jsonl").write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "eval_sha256"):
            lineage.verify(self.root)

    def test_changed_protocol(self):
        (self.root / "eval/protocol.md").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "protocol_sha256"):
            lineage.verify(self.root)

    def test_changed_revalidation_predictions(self):
        self.update(self.root / "reports/airflow/reproducibility.json", "revalidation",
                    "prediction_sha256", "final/test.csv", value="0"*64)
        with self.assertRaisesRegex(ValueError, "prediction_sha256"):
            lineage.verify(self.root)

    def test_changed_original_selection(self):
        self.update(self.root / "reports/service/selection-v3.json", "protocol_sha256", value="0"*64)
        with self.assertRaisesRegex(ValueError, "selection_sha256"):
            lineage.verify(self.root)

    def test_feature_order(self):
        self.update(self.root / "reports/service/selection-v3.json", "models", "B", "features",
                    value=list(reversed(lineage.FEATURES["B"])))
        with self.assertRaisesRegex(ValueError, "features"):
            lineage.verify(self.root)

    def test_corrupt_rollback_package(self):
        (self.root / "serving/v2/model.skops").write_bytes(b"oops")
        with self.assertRaisesRegex(ValueError, "v2.*sha256"):
            lineage.verify(self.root)

    def test_mismatched_run_on_rollback(self):
        self.update(self.summary, "phases", 1, "run_id", value="0"*32)
        with self.assertRaisesRegex(ValueError, "rollback.*run_id"):
            lineage.verify(self.root)

    def test_missing_or_misassigned_trace(self):
        restore_id = lineage.read(self.summary)["phases"][2]["request_id"]
        for request_id in ("unknown", restore_id):
            self.update(self.summary, "phases", 0, "request_id", value=request_id)
            with self.subTest(request_id=request_id), self.assertRaisesRegex(ValueError, "request_id"):
                lineage.verify(self.root)

    def test_changed_response_probability(self):
        lines = self.requests.read_text(encoding="utf-8").splitlines()
        lines[-1] = json.dumps({**json.loads(lines[-1]), "p_d1": 0.1})
        self.requests.write_text("\n".join(lines), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "restore.*p_d1"):
            lineage.verify(self.root)

    def test_cli_overwrites_success_on_blocked_gate(self):
        with patch.object(lineage, "ROOT", self.root), patch("builtins.print"):
            self.assertEqual(lineage.main(), 0)
            self.update(self.root / "artifacts/gate.json", "passed", value=False)
            self.assertEqual(lineage.main(), 1)
        report = lineage.read(self.root / "artifacts/lineage.json")
        self.assertIs(report["passed"], False)
        self.assertIn("passed", report["reason"])
