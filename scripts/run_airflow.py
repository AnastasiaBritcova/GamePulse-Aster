"""Одна команда для локального DAG. Метаданные Airflow и MLflow разделены."""

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / ".airflow"
OUT = ROOT / "artifacts" / "airflow"
AIRFLOW = ROOT / ".venv-airflow/bin/airflow"
DAG_ID = "gamepulse_d1"
STEPS = ("prepare", "evaluate", "validate", "publish")


def setup():
    os.chdir(ROOT)
    os.environ.update({
        "AIRFLOW_HOME": str(HOME), "AIRFLOW__CORE__DAGS_FOLDER": str(ROOT / "dags"),
        "AIRFLOW__CORE__LOAD_EXAMPLES": "False", "AIRFLOW__CORE__EXECUTOR": "LocalExecutor",
        "AIRFLOW__USAGE_DATA_COLLECTION__ENABLED": "False", "AIRFLOW__LOGGING__LOGGING_LEVEL": "INFO",
        "MLFLOW_ENABLE_TELEMETRY": "false", "MLFLOW_LOGGING_LEVEL": "WARNING",
        "MLFLOW_DISABLE_AGENT_HINT": "1", "MPLCONFIGDIR": str(HOME / "mpl"),
        "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    })
    HOME.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True, parents=True)
    if not AIRFLOW.is_file() or not (ROOT / ".venv/bin/python").is_file():
        raise SystemExit("Сначала установите окружения .venv и .venv-airflow по README")
    with (HOME / "migration.log").open("a") as log:
        subprocess.run([str(AIRFLOW), "db", "migrate"], stdout=log, stderr=subprocess.STDOUT,
                       check=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def state_from_db(token):
    with sqlite3.connect(f"file:{HOME / 'airflow.db'}?mode=ro", uri=True) as db:
        runs = db.execute("SELECT run_id,state,conf,start_date,end_date FROM dag_run WHERE dag_id=?",
                          (DAG_ID,)).fetchall()
        run_id, state, _, start, end = next(row for row in runs if token in str(row[2]))
        tasks = dict(db.execute("SELECT task_id,state FROM task_instance WHERE dag_id=? AND run_id=?",
                                (DAG_ID, run_id)))
    return run_id, state, {step: tasks.get(step) for step in STEPS}, start, end


def current_version():
    with sqlite3.connect(f"file:{ROOT / 'mlflow.db'}?mode=ro", uri=True) as db:
        alias = db.execute("SELECT version FROM registered_model_aliases WHERE name=? AND alias=?",
                           ("GamePulse-D1-retention", "champion")).fetchone()
    return str(alias[0]) if alias else None


def execute(scenario):
    token = uuid4().hex
    config = json.dumps({"scenario": scenario, "invocation": token})
    stamp = datetime.now(timezone.utc).isoformat()
    logfile = OUT / (token + ".log")
    with logfile.open("x") as log:
        proc = subprocess.run([str(AIRFLOW), "dags", "test", "-c", config, DAG_ID, stamp],
                              stdout=log, stderr=subprocess.STDOUT)
    try:
        run_id, state, tasks, start, end = state_from_db(token)
        batch = "af_" + hashlib.sha256(run_id.encode()).hexdigest()[:12]
        folder = OUT / batch
        prepared = read(folder / "prepare.json")
        decision = read(folder / "decision.json")
    except (StopIteration, OSError, ValueError):
        print(f"Подробности в {logfile.relative_to(ROOT)}", file=sys.stderr)
        raise
    logfile.rename(folder / "airflow.log")
    release = folder / "release.json"
    after = current_version()
    success = (state == "success" and all(t == "success" for t in tasks.values())
               and decision["passed"] and release.exists() and read(release)["after"] == after)
    blocked = (state == "failed" and tasks == dict(zip(STEPS, ("success", "success", "failed", "upstream_failed")))
               and not decision["passed"] and not release.exists() and prepared["before"] == after)
    if not ((scenario == "normal" and success) or (scenario == "constant" and blocked)):
        raise RuntimeError(f"Неожиданный итог {batch} — {state}, {tasks}. Проверьте airflow.log")
    selection = read(folder / "models" / batch / "selection.json")
    result = {**prepared, "dag": DAG_ID, "state": state, "tasks": tasks, "start": start,
              "end": end, "after": after, "brier": decision["result"]["brier"],
              "constant_brier": decision["result"]["constant_brier"], "limit": decision["limit"],
              "reason": decision["reason"], "airflow_exit_code": proc.returncode,
              "mlflow": {"Baseline": selection["baseline"]["run_id"],
                         **{k: row["run_id"] for k, row in selection["models"].items()}}}
    (folder / "run.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"{batch} · {state} · {scenario} · Brier {result['brier']:.6f} · champion {after}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["normal", "constant", "demo"], default="normal", nargs="?")
    args = parser.parse_args()
    setup()
    if args.mode == "demo":
        series = [execute("normal"), execute("constant"), execute("normal")]
        target = OUT / series[0]["batch"] / "runs.json"
        target.write_text(json.dumps(series, ensure_ascii=False, indent=2) + "\n")
        print(target.relative_to(ROOT))
    else:
        result = execute(args.mode)
        if result["state"] != "success":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
