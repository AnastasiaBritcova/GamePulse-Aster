"""Сбой контрольного прогноза после переключения champion во временной базе MLflow."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from gamepulse import release
from gamepulse.model import CASES, predict_one
from gamepulse.serving import SERVING, load_model
from gamepulse.train import REGISTRY, ROOT, mlflow, write_json


def check_rollback(previous=2):
    """Проверяем только publish после допуска. Обучение и рабочий реестр не используются."""
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        uri = "sqlite:///" + str(folder / "registry.db")
        client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
        client.create_registered_model(REGISTRY)
        case = json.loads(CASES.read_text(encoding="utf-8").splitlines()[1])
        reference = release.read(ROOT / "reports/service/summary.json")["phases"][0]
        expected = reference["p_d1"]
        if reference["case"] != case["id"] or case["id"] != "case02":
            raise RuntimeError("Проверьте контрольный пример в отчёте выпуска")
        alias_uri = f"models:/{REGISTRY}@champion"

        # Во временной базе свои номера версий. Запоминаем, какой снимок за каждым стоит.
        snapshots = {}

        def register(snapshot):
            _, meta = load_model(snapshot)
            source = (SERVING / f"v{snapshot}").as_uri()
            mv = client.create_model_version(REGISTRY, source, tags={"sha256": meta["sha256"]})
            snapshots[str(mv.version)] = snapshot
            return str(mv.version)

        def load_champion(model_uri):
            # Только этот клиент может разрешать URI. Глобальные настройки MLflow не меняем.
            if model_uri != alias_uri:
                raise RuntimeError("Запрошена другая модель")
            mv = client.get_model_version_by_alias(REGISTRY, "champion")
            snapshot = snapshots[str(mv.version)]
            model, meta = load_model(snapshot)
            if mv.source != (SERVING / f"v{snapshot}").as_uri() or mv.tags["sha256"] != meta["sha256"]:
                raise RuntimeError("Снимок не совпадает с зарегистрированным")
            return model

        before = None
        if previous is not None:
            before = register(previous)
            client.set_registered_model_alias(REGISTRY, "champion", before)
        candidate = register(3)
        final = folder / "models" / folder.name / "final"
        final.mkdir(parents=True)
        write_json(final / "trace.json", {"p_d1": expected})
        observed = {}

        def inject_failure(model, values):
            observed["during"] = release.champion(client)
            observed["raw_p_d1"] = predict_one(model, values)
            return 0.0  # Имитируем испорченный ответ после корректного расчёта.

        # Подставляем уже допущенный снимок. Алиас меняет и восстанавливает сам publish.
        adapter = SimpleNamespace(sklearn=SimpleNamespace(load_model=load_champion))
        with (patch.object(release, "setup_tracking", return_value=client),
              patch.object(release, "require_approval", return_value={"registry_version": candidate}),
              patch.object(release, "register_candidate"),
              patch.object(release, "mlflow", adapter),
              patch.object(release, "predict_one", inject_failure)):
            try:
                release.publish(folder, {"before": before, "scenario": "normal"})
            except RuntimeError as exc:
                if str(exc) != "Не прошёл контрольный прогноз по champion":
                    raise
            else:
                raise RuntimeError("Сбой не прервал выпуск")

        after = release.champion(client)
        published = (folder / "release.json").exists()
        if observed.get("during") != candidate or after != before or published:
            raise RuntimeError("Нарушен порядок переключения и отката")
        restored = predict_one(load_champion(alias_uri), case["input"]) if after else None
        for value in [observed["raw_p_d1"]] + ([] if after is None else [restored]):
            if not math.isclose(value, expected, abs_tol=1e-6, rel_tol=0):
                raise RuntimeError("Фактический прогноз не совпадает с контрольным")
        return {
            "snapshot_before": snapshots.get(before), "snapshot_during": snapshots[observed["during"]],
            "snapshot_after": snapshots.get(after), "case": case["id"], "expected_p_d1": expected,
            "candidate_p_d1": observed["raw_p_d1"], "injected_p_d1": 0.0, "restored_p_d1": restored,
            "release_json_created": published, "passed": True,
        }


if __name__ == "__main__":
    output = ROOT / "artifacts" / "rollback.json"
    output.unlink(missing_ok=True)
    report = {
        "registry": "Temporary MLflow SQLite",
        "scope": "publish after approval, pre-registered local snapshots, simulated prediction fault",
        "rollback": check_rollback(), "first_release": check_rollback(None),
    }
    output.parent.mkdir(exist_ok=True)
    write_json(output, report)
    print(json.dumps(report, indent=2))
