"""Сравнение A и B на валидации и отдельный этап финальной проверки D1."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema, TensorSpec
from sklearn.metrics import brier_score_loss, roc_auc_score

from .cohorts import TARGET, split_by_time
from .data import load_players
from .generate import PLAYERS, generate_players, save_csv
from .model import CASES, FEATURES, SEED, check_examples, make_model, predict_one

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "d1"
EXPERIMENT = "GamePulse-D1"
REGISTRY = "GamePulse-D1-retention"
PROTOCOL = CASES.with_name("protocol.md")
DATA_SHA = "0fc5cb96a2daff39e6b29a94a0acacabea79f610525aeabd5cba8761b8733c84"
PACKAGES = ("scikit-learn", "numpy", "pandas", "scipy", "skops", "mlflow")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def revision():
    """Record the checked-out revision, or the declared tag of a local release build."""
    if (ROOT / ".git").exists():
        head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True)
        if head.returncode == 0:
            dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
            return head.stdout.strip() + ("-dirty" if dirty else "")
    # The release tag is declared before packaging and verified after the commit.
    if os.environ.get("GAMEPULSE_BUILD_TAG") == "v2.0.0":
        return "refs/tags/v2.0.0"
    return "sha256:" + fingerprint()


def fingerprint():
    files = [*sorted((ROOT / "gamepulse").glob("*.py")), PROTOCOL, CASES,
             ROOT / "requirements-ml.txt", ROOT / "requirements-api.txt", ROOT / "requirements.lock",
             ROOT / "dags/gamepulse_d1.py", ROOT / "scripts/run_airflow.py",
             ROOT / "requirements-airflow.lock", ROOT / ".python-version"]
    digest = hashlib.sha256()
    for path in files:
        digest.update(f"{path.relative_to(ROOT)} {sha(path)}\n".encode())
    return digest.hexdigest()


def setup_tracking():
    # Хранилище и реестр используют только локальную базу этого проекта.
    uri = "sqlite:///" + str(ROOT / "mlflow.db")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        client.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return client


def cohorts():
    if not PLAYERS.exists():
        save_csv(generate_players(seed=SEED), PLAYERS)
    if sha(PLAYERS) != DATA_SHA:
        raise ValueError("Для протокола v2 требуется исходный players.csv с seed=42")
    return split_by_time(load_players(PLAYERS))


def scores(y, probs, constant):
    if not np.isfinite(probs).all() or not ((0 <= probs) & (probs <= 1)).all():
        raise ValueError("Некорректные вероятности")
    return {"brier": float(brier_score_loss(y, probs)),
            "constant_brier": float(brier_score_loss(y, np.full(len(y), constant))),
            "roc_auc": float(roc_auc_score(y, probs)),
            "mean_probability": float(probs.mean()), "observed_d1": float(y.mean()),
            "n": len(y)}


def choose(results):
    passed = [key for key, row in results.items()
              if row["checks_passed"] == 12 and row["brier"] < row["constant_brier"]]
    return min(passed, key=lambda k: (results[k]["brier"], k)) if passed else None


def passes_final(result, limit):
    return result["brier"] < min(limit, result["constant_brier"])


def prediction_file(path, frame, probs):
    pd.DataFrame({"player_id": frame.player_id, "actual_d1": frame[TARGET],
                  "p_d1": probs}).to_csv(path, index=False, float_format="%.12f")


def signature(cols):
    inputs = Schema([ColSpec("long", c) for c in cols])
    return ModelSignature(inputs, Schema([TensorSpec(np.dtype("float64"), (-1, 2))]))


def evaluate(folder, data=None):
    if data is None:
        data = cohorts()
    train, valid = data["train"], data["validation"]
    y = train[TARGET].astype(int)
    constant = float(y.mean())
    setup_tracking()
    folder.mkdir(parents=True, exist_ok=False)
    selection = {
        "protocol": "v2", "eval_sha256": sha(CASES), "protocol_sha256": sha(PROTOCOL),
        "code_sha256": fingerprint(), "git_ref": revision(), "data_sha256": DATA_SHA,
        "seed": SEED, "python": platform.python_version(), "packages": {p: version(p) for p in PACKAGES},
        "split_sizes": {name: len(frame) for name, frame in data.items()},
        "constant_probability": constant, "models": {},
    }
    pd.concat([g[["player_id"]].assign(split=name) for name, g in data.items()]).to_csv(
        folder / "split.csv", index=False)
    shared_tags = {"code_sha256": selection["code_sha256"], "eval_version": "v2",
                   "eval_sha256": selection["eval_sha256"], "data_sha256": DATA_SHA,
                   "git_ref": selection["git_ref"], "batch": folder.name}
    # Baseline uses the training prevalence. Only A and B are release candidates.
    with mlflow.start_run(run_name="Baseline", tags={**shared_tags, "variant": "Baseline"}) as run:
        mlflow.log_params({"strategy": "train_mean", "train_size": len(y), "seed": SEED,
                           "probability": constant, "task": "returned_d1 at 24h",
                           "python": selection["python"], **selection["packages"]})
        p = np.full(len(valid), constant)
        baseline = scores(valid[TARGET].astype(int), p, constant)
        mlflow.log_metrics({"val_" + k: v for k, v in baseline.items()})
        selection["baseline"] = {**baseline, "run_id": run.info.run_id}
        dest = folder / "baseline"
        dest.mkdir()
        prediction_file(dest / "validation.csv", valid, p)
        mlflow.log_artifacts(str(dest), "validation")
        for f in (PROTOCOL, CASES, folder / "split.csv"):
            mlflow.log_artifact(str(f), "protocol")
        print(f"Baseline · validation Brier {baseline['brier']:.6f}", flush=True)
    for key, columns in FEATURES.items():
        dest = folder / key
        dest.mkdir()
        tags = {**shared_tags, "variant": key}
        with mlflow.start_run(run_name=f"{key}-logistic", tags=tags) as run:
            model = make_model(key)
            mlflow.log_params({
                "seed": SEED, "features": ",".join(columns), "python": platform.python_version(),
                "train_size": len(y), "preprocess": "StandardScaler",
                "C": 1.0, "solver": "lbfgs", "max_iter": 1000,
                "constant_probability": constant, "task": "returned_d1 at 24h",
                **selection["packages"],
            })
            model.fit(train[list(columns)], y)
            p = model.predict_proba(valid[list(columns)])[:, 1]
            checks = check_examples(model)
            result = scores(valid[TARGET].astype(int), p, constant)
            result["checks_passed"] = sum(case["passed"] for case in checks)
            write_json(dest / "checks.json", checks)
            prediction_file(dest / "validation.csv", valid, p)
            mlflow.log_metrics({"val_" + k: v for k, v in result.items()})
            mlflow.log_artifacts(str(dest), "validation")
            for f in (PROTOCOL, CASES, folder / "split.csv", ROOT / "requirements-ml.txt",
                      ROOT / "requirements-api.txt", ROOT / "requirements.lock"):
                mlflow.log_artifact(str(f), "protocol")
            info = mlflow.sklearn.log_model(
                model, name=f"logistic-{key}", serialization_format="skops",
                signature=signature(columns), pyfunc_predict_fn="predict_proba",
                pip_requirements=[f"{package}=={version(package)}" for package in PACKAGES],
            )
            result.update(run_id=run.info.run_id, model_uri=info.model_uri, features=list(columns))
            selection["models"][key] = result
            print(f"{key} · validation Brier {result['brier']:.6f} · проверок {result['checks_passed']}/12",
                  flush=True)
    winner = choose(selection["models"])
    selection["selected"] = winner
    selection["brier_limit"] = selection["baseline"]["brier"]
    write_json(folder / "selection.json", selection)
    client = mlflow.MlflowClient()
    client.log_artifact(selection["baseline"]["run_id"], str(folder / "selection.json"), "protocol")
    for key, result in selection["models"].items():
        client.log_artifact(result["run_id"], str(folder / "selection.json"), "protocol")
        client.set_tag(result["run_id"], "selected_on_validation", str(key == winner))
    print(f"Выбор на валидации — {winner or 'нет допуска'}. Порог {selection['brier_limit']:.6f}")
    if not winner:
        raise SystemExit("Обе версии отклонены. Тест не использован.")


def assess(folder, *, constant_control=False):
    selection = json.loads((folder / "selection.json").read_text())
    key = selection["selected"]
    if not key or key != choose(selection["models"]):
        raise ValueError("Нет подтверждённого выбора на валидации")
    if fingerprint() != selection["code_sha256"] or sha(PLAYERS) != selection["data_sha256"]:
        raise ValueError("После валидации изменились код, протокол или данные")
    if (folder / "final.json").exists():
        raise ValueError("Финальная оценка уже сохранена")
    row = selection["models"][key]
    client = setup_tracking()
    prior = mlflow.artifacts.download_artifacts(run_id=row["run_id"],
                                              artifact_path="protocol/selection.json")
    if sha(Path(prior)) != sha(folder / "selection.json"):
        raise ValueError("Локальный выбор отличается от сохранённого в MLflow")
    model = mlflow.sklearn.load_model(row["model_uri"])
    checks = check_examples(model)
    if len(checks) != 12 or not all(x["passed"] for x in checks):
        raise ValueError("Модель не прошла контрольные примеры после загрузки")
    groups = cohorts()
    test = groups["test"]
    cols = row["features"]
    baseline_p = np.full(len(test), selection["constant_probability"])
    baseline_test = scores(test[TARGET].astype(int), baseline_p, selection["constant_probability"])
    baseline_id = selection["baseline"]["run_id"]
    for metric in ("brier", "roc_auc", "n", "mean_probability", "observed_d1"):
        client.log_metric(baseline_id, "test_" + metric, baseline_test[metric])
    if constant_control:
        p = baseline_p
    else:
        p = model.predict_proba(test[cols])[:, 1]
    result = scores(test[TARGET].astype(int), p, selection["constant_probability"])
    result.update(selected=key, run_id=row["run_id"], selection_sha256=sha(folder / "selection.json"),
                  passed=passes_final(result, selection["brier_limit"]))
    path = folder / "final"
    path.mkdir(exist_ok=True)
    prediction_file(path / "test.csv", test, p)
    if constant_control:
        result.update(selected="Baseline", run_id=baseline_id, control=True)
        return result
    for metric in ("brier", "constant_brier", "roc_auc", "n", "mean_probability", "observed_d1"):
        client.log_metric(row["run_id"], "test_" + metric, result[metric])
    return result


def register_candidate(folder, result):
    selection = json.loads((folder / "selection.json").read_text())
    key = selection["selected"]
    row = selection["models"][key]
    path = folder / "final"
    if (not result["passed"] or result.get("control") or key != result["selected"]
            or row["run_id"] != result["run_id"]
            or not passes_final(result, selection["brier_limit"])
            or result["selection_sha256"] != sha(folder / "selection.json")
            or fingerprint() != selection["code_sha256"]):
        raise ValueError("Условия регистрации не выполнены")
    client = setup_tracking()
    groups = cohorts()
    test = groups["test"]
    cols = row["features"]
    saved = pd.read_csv(path / "test.csv")
    if saved.player_id.tolist() != test.player_id.tolist():
        raise ValueError("Контрольная выборка изменилась")
    p = saved.p_d1.to_numpy()
    registered = mlflow.register_model(row["model_uri"], REGISTRY,
                                        tags={"protocol": "v2", "variant": key, "batch": folder.name})
    uri = f"models:/{REGISTRY}/{registered.version}"
    if registered.run_id != row["run_id"]:
        raise RuntimeError("Версия в реестре связана с другим запуском")
    restored = mlflow.sklearn.load_model(uri)
    check = restored.predict_proba(test[cols])[:, 1]
    np.testing.assert_allclose(check, p, rtol=0, atol=1e-12)
    result.update(registry_uri=uri, registry_version=registered.version,
                  max_reload_error=float(np.max(np.abs(check - p))))
    fresh = groups["predict"]
    future = restored.predict_proba(fresh[cols])[:, 1]
    prediction_file(path / "pending_d1.csv", fresh, future)
    example = json.loads(CASES.read_text().splitlines()[1])
    start = perf_counter()
    prob = predict_one(restored, example["input"])
    write_json(path / "trace.json", {
        "request_id": uuid4().hex, "case": example["id"], "run_id": row["run_id"],
        "model": uri, "status": "ok", "n_features": len(cols),
        "elapsed_ms": round(1000 * (perf_counter() - start), 3), "p_d1": prob,
    })
    client.set_registered_model_alias(REGISTRY, "candidate", registered.version)
    write_json(folder / "final.json", result)
    client.log_artifacts(row["run_id"], str(path), "final")
    client.log_artifact(row["run_id"], str(folder / "final.json"), "final")
    client.set_tag(row["run_id"], "final_check", "passed" if result["passed"] else "blocked")
    print(json.dumps(result, indent=2))


def finalize(folder):
    result = assess(folder)
    if not result["passed"]:
        write_json(folder / "final.json", result)
        setup_tracking().set_tag(result["run_id"], "final_check", "blocked")
        raise SystemExit("Регистрация заблокирована, рабочая версия не изменена.")
    register_candidate(folder, result)


def main():
    parser = argparse.ArgumentParser(description="GamePulse · прогноз возврата D1")
    parser.add_argument("step", choices=["validate", "finalize"])
    parser.add_argument("--batch", default="v2", help="Имя папки эксперимента")
    args = parser.parse_args()
    if not args.batch.replace("-", "").replace("_", "").isalnum():
        parser.error("Для имени эксперимента используйте буквы, цифры, дефис и подчёркивание")
    folder = OUT / args.batch
    if args.step == "validate":
        if folder.exists():
            parser.error("Такой эксперимент уже есть. Выберите другое имя через --batch")
        evaluate(folder)
    else:
        if not (folder / "selection.json").exists():
            parser.error("Сначала выполните validate для этой группы запусков")
        finalize(folder)


if __name__ == "__main__":
    main()
