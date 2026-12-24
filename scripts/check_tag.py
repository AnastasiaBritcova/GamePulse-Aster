"""Проверить локальный выпуск по тегу Git и при необходимости сверить повтор обучения."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from gamepulse.train import ROOT, fingerprint, sha


TAG = "refs/tags/v2.0.0"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(batch=None):
    commit = git("rev-parse", "--verify", TAG + "^{commit}")
    require(git("rev-parse", "HEAD") == commit, "Откройте версию v2.0.0")
    require(not git("status", "--porcelain", "--untracked-files=no"), "Есть изменения в файлах выпуска")
    runs = read("reports/airflow/runs.json")
    checks = read("reports/airflow/reproducibility.json")
    hashes = checks["identical_prediction_sha256"]
    require(len(runs) == 3, "Ожидались три запуска Airflow")
    code = fingerprint()
    for row in runs:
        require(row["git_ref"] == TAG and row["code_sha256"] == code, "Версия DAG не совпала с кодом")
    for version in (2, 3):
        model = read(f"serving/v{version}/manifest.json")
        ref = read(f"reports/service/selection-v{version}.json")
        require(ref["git_ref"] == TAG and ref["code_sha256"] == code, "Версия обучения не совпала с кодом")
        require(model["run_id"] == ref["models"][ref["selected"]]["run_id"], "Неверный запуск MLflow")
        require(sha(ROOT / f"serving/v{version}/model.skops") == model["sha256"], "Снимок модели изменён")
    require(read("gamepulse/monitor_reference.json")["training_git_ref"] == TAG, "Ошибка версии мониторинга")
    result = {"tag": TAG, "commit": commit, "code_sha256": code, "run_id": model["run_id"]}
    if batch:
        require(re.fullmatch(r"[a-zA-Z0-9_-]+", batch), "Неверное имя группы")
        path = Path("artifacts/d1") / batch
        repeat = read(path / "selection.json")
        for field in ("protocol", "seed", "eval_sha256", "protocol_sha256", "code_sha256",
                      "data_sha256", "selected", "split_sizes"):
            require(ref[field] == repeat[field], f"В повторе отличается {field}")
        require(repeat["git_ref"] in (commit, TAG), "В повторе использована другая версия кода")
        require(sha(ROOT / path / "split.csv") == checks["original_sha256"]["split.csv"],
                "Выборки не совпадают")
        for filename, expected in hashes.items():
            require(sha(ROOT / path / filename) == expected, f"Не совпал файл {filename}")
        result.update(batch=batch, identical_predictions=len(hashes))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", help="Имя группы после выполнения validate и finalize")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.batch), indent=2))
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Ошибка проверки выпуска — {error}")
