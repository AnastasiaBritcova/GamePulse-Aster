"""Локальный DAG GamePulse. Зависимости ML изолированы от Airflow."""

import hashlib
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from airflow.sdk import DAG, Param, get_current_context, task

ROOT = Path(__file__).resolve().parents[1]
STEPS = ("prepare", "evaluate", "validate", "publish")


def run_step(step):
    context = get_current_context()
    run_id = context["run_id"]
    scenario = context["dag_run"].conf.get("scenario", "normal")
    if scenario not in ("normal", "constant"):
        raise ValueError("Неизвестный сценарий")
    batch = "af_" + hashlib.sha256(run_id.encode()).hexdigest()[:12]
    subprocess.run(
        [str(ROOT / ".venv/bin/python"), "-m", "gamepulse.release",
         step, batch, scenario, run_id],
        cwd=ROOT, check=True,
    )


with DAG(
    "gamepulse_d1",
    start_date=datetime(2026, 9, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={"scenario": Param("normal", enum=["normal", "constant"])},
    tags=["gamepulse", "retention"],
) as dag:
    prepare, evaluate, validate, publish = [
        task(task_id=name, retries=0, do_xcom_push=False)(run_step)(name) for name in STEPS
    ]
    prepare >> evaluate >> validate >> publish
