"""Входы и результаты четырёх задач локального DAG GamePulse."""

import argparse
import hashlib
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from .model import CASES, predict_one
from .train import (
    DATA_SHA, REGISTRY, ROOT, SEED, assess, cohorts, evaluate, fingerprint, mlflow,
    passes_final, register_candidate, revision, setup_tracking, sha, write_json,
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def champion(client):
    try:
        value = client.get_registered_model(REGISTRY).aliases.get("champion")
        return str(value) if value is not None else None
    except mlflow.exceptions.MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise


def prepare(folder, scenario, run_id):
    data = cohorts()
    folder.mkdir(parents=True, exist_ok=False)
    manifest = pd.concat([g[["player_id"]].assign(split=key) for key, g in data.items()])
    if not manifest.player_id.is_unique:
        raise ValueError("Выборки пересекаются")
    manifest.to_csv(folder / "split.csv", index=False)
    write_json(folder / "prepare.json", {
        "batch": folder.name, "run_id": run_id, "scenario": scenario,
        "before": champion(setup_tracking()), "git_ref": revision(),
        "seed": SEED, "data_sha256": DATA_SHA, "code_sha256": fingerprint(),
        "split_sha256": sha(folder / "split.csv"), "sizes": manifest.split.value_counts().to_dict(),
    })


def verify(folder, scenario, run_id):
    info = read(folder / "prepare.json")
    if (info["run_id"] != run_id or info["scenario"] != scenario
            or info["git_ref"] != revision()
            or info["code_sha256"] != fingerprint() or info["data_sha256"] != DATA_SHA
            or info["split_sha256"] != sha(folder / "split.csv")):
        raise ValueError("Параметры или файлы запуска изменились")
    return info


def evaluate_models(folder):
    data = cohorts()
    manifest = pd.read_csv(folder / "split.csv")
    for key, frame in data.items():
        planned = manifest.loc[manifest.split.eq(key), "player_id"]
        if planned.tolist() != frame.player_id.tolist():
            raise ValueError("Состав выборки отличается от подготовленного")
    evaluate(folder / "models" / folder.name, data=data)


def validate(folder, scenario):
    models = folder / "models" / folder.name
    selection = read(models / "selection.json")
    if sha(models / "split.csv") != sha(folder / "split.csv"):
        raise ValueError("Выборки обучения отличаются от подготовленных")
    with (folder / "tests.log").open("w", encoding="utf-8") as log:
        # Проверки HTTP и отката требуют упакованных снимков и идут в CI после выпуска.
        modules = [f"tests.test_{k}" for k in ("gamepulse", "generate", "cohorts", "model",
                                              "release.ReleaseTests", "gate", "analysis")]
        subprocess.run([sys.executable, "-m", "unittest", "-v", *modules],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = assess(models, constant_control=scenario == "constant")
    limit = selection["brier_limit"]
    passed = passes_final(result, limit)
    decision = {
        "scenario": scenario, "passed": passed, "limit": limit,
        "reason": "Ошибка ниже обеих границ" if passed else "Brier достиг порога выпуска или значения Brier для Baseline",
        "result": result, "test_sha256": sha(models / "final" / "test.csv"),
    }
    write_json(folder / "decision.json", decision)
    client = setup_tracking()
    for row in (selection["baseline"], *selection["models"].values()):
        run = row["run_id"]
        client.set_tag(run, "airflow_batch", folder.name)
        client.set_tag(run, "airflow_scenario", scenario)
        client.log_artifact(run, str(folder / "decision.json"), "airflow")
    print(f"Brier {result['brier']:.6f}, порог {limit:.6f}, Brier для Baseline {result['constant_brier']:.6f}")
    if not passed:
        raise SystemExit("Выпуск заблокирован. " + decision["reason"])


def require_approval(folder):
    decision = read(folder / "decision.json")
    result = decision["result"]
    models = folder / "models" / folder.name
    selected = read(models / "selection.json")
    if (not decision["passed"] or not result["passed"] or decision["scenario"] != "normal"
            or result.get("control") or not passes_final(result, selected["brier_limit"])
            or decision["limit"] != selected["brier_limit"]
            or decision["test_sha256"] != sha(models / "final" / "test.csv")
            or result["selection_sha256"] != sha(models / "selection.json")):
        raise ValueError("Нет подтверждённого допуска к выпуску")
    return result


def publish(folder, info):
    result = require_approval(folder)
    client = setup_tracking()
    if champion(client) != info["before"] or info["scenario"] != "normal":
        raise ValueError("Изменилась рабочая версия или выбран контрольный сценарий")
    models = folder / "models" / folder.name
    register_candidate(models, result)
    new = str(result["registry_version"])
    example = json.loads(CASES.read_text().splitlines()[1])
    expected = read(models / "final" / "trace.json")["p_d1"]
    try:
        client.set_registered_model_alias(REGISTRY, "champion", new)
        live_model = mlflow.sklearn.load_model(f"models:/{REGISTRY}@champion")
        actual = predict_one(live_model, example["input"])
        if champion(client) != new or not np.isclose(actual, expected, rtol=0, atol=1e-12):
            raise RuntimeError("Не прошёл контрольный прогноз по champion")
        write_json(folder / "release.json", {
            "batch": folder.name, "before": info["before"], "after": new,
            "model": result["registry_uri"], "run_id": result["run_id"],
            "smoke_case": example["id"], "p_d1": actual, "alias": "champion",
        })
    except Exception:
        if champion(client) == new:
            if info["before"] is None:
                client.delete_registered_model_alias(REGISTRY, "champion")
            else:
                client.set_registered_model_alias(REGISTRY, "champion", info["before"])
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "evaluate", "validate", "publish"])
    parser.add_argument("batch")
    parser.add_argument("scenario", choices=["normal", "constant"])
    parser.add_argument("run_id")
    args = parser.parse_args()
    expected = "af_" + hashlib.sha256(args.run_id.encode()).hexdigest()[:12]
    if args.batch != expected:
        parser.error("Имя папки не соответствует запуску")
    folder = ROOT / "artifacts" / "airflow" / expected
    if args.step == "prepare":
        prepare(folder, args.scenario, args.run_id)
        return
    info = verify(folder, args.scenario, args.run_id)
    if args.step == "evaluate":
        evaluate_models(folder)
    elif args.step == "validate":
        validate(folder, args.scenario)
    else:
        publish(folder, info)


if __name__ == "__main__":
    main()
