"""Проверка нормального окна, нарушения связи с метками и восстановления по ключу."""

import json
import math
from pathlib import Path

from gamepulse.monitoring import REFERENCE, WINDOW, replay
from gamepulse.serving import load_model

ROOT = Path(__file__).resolve().parents[1]


def evaluate():
    training = json.loads((ROOT / "reports/service/selection-v3.json").read_text())
    gate = json.loads((ROOT / "reports/service/gate.json").read_text())
    expected = {k: training[k] for k in ("seed", "data_sha256", "brier_limit", "constant_probability")}
    expected.update(training_git_ref=training["git_ref"], test_brier=gate["test"]["brier"])
    if REFERENCE != expected:
        raise ValueError("Порог или данные мониторинга не совпадают с отчётами обучения")
    phases = []
    for version in (3, 2):
        model, meta = load_model(version)
        quality = replay(model)
        if not (quality["normal"]["n"] == WINDOW and quality["normal"]["status"] == "ok"
                and quality["degraded"]["status"] == "alert"
                and quality["normal"] == quality["restored"]
                and math.isclose(quality["test_brier"], REFERENCE["test_brier"], abs_tol=1e-8)):
            raise ValueError(f"v{version} — не подтверждено обнаружение сбоя и восстановление")
        phases.append({"model_version": version, "run_id": meta["run_id"], "quality": quality})
    return {"passed": True, "window": WINDOW, "checks": phases}


def main():
    output = ROOT / "artifacts/monitoring.json"
    output.parent.mkdir(exist_ok=True)
    output.unlink(missing_ok=True)
    report = evaluate()
    output.write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    for row in report["checks"]:
        q = row["quality"]
        print("v%d · Brier" % row["model_version"], " → ".join(
            f"{q[s]['brier']:.6f}" for s in ("normal", "degraded", "restored")))


if __name__ == "__main__":
    main()
