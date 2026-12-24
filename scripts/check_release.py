"""Запустить три независимых процесса API и проверить выпуск, откат и восстановление."""

import json
import math
import os
import platform
import socket
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from .smoke import EXAMPLE, ROOT, call, check, smoke

OUT = ROOT / "artifacts" / "service"


@contextmanager
def server(version, log):
    env = dict(os.environ, GAMEPULSE_MODEL_VERSION=str(version), OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "gamepulse.api:app", "--fd", str(sock.fileno()),
             "--no-access-log", "--log-level", "warning"],
            stdout=log, pass_fds=(sock.fileno(),), env=env, cwd=ROOT)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise


def exercise(url):
    cases = (ROOT / "eval/ml_cases.jsonl").read_text().splitlines()
    for row in cases:
        case = json.loads(row)
        code = 422 if case["expected"] == "reject" else 200
        payload = call(url, "/predict", case["input"], code)
        if code == 200:
            check(0 <= payload["p_d1"] <= 1, "Вероятность вне диапазона")
    call(url, "/predict", b"", 400)
    call(url, "/predict", b"{" + b" " * 1024, 413)
    call(url, "/predict", b"INVALID_TEST_TOKEN", 415, "text/plain")
    call(url, "/predict", {**EXAMPLE, "player_id": "INVALID_TEST_TOKEN"}, 422)
    for _ in range(25):
        call(url, "/predict", EXAMPLE)


def stats(samples):
    samples = sorted(samples)
    return {f"p{p}": samples[math.ceil(p / 100 * len(samples)) - 1] for p in (50, 95, 100)}


def summarize(lines):
    rows = [json.loads(line) for line in lines]
    check(len({r["request_id"] for r in rows}) == len(rows), "Повторился request_id")
    valid = [r for r in rows if r["path"] == "/predict" and r["status"] == 200]
    rejected = [r for r in rows if 400 <= r["status"] < 500]
    failures = sum(r["status"] >= 500 for r in rows)
    check(len(rows) == 50 and len(valid) == 37 and len(rejected) == 7 and not failures,
          "Неполный лог или неожиданный статус")
    check(all("inference_ms" not in r and "p_d1" not in r for r in rejected),
          "Отклонённый ввод попал в прогноз")
    return {"requests": len(rows), "status": dict(Counter(r["status"] for r in rows)),
            "expected_4xx": len(rejected), "server_errors": failures,
            "successful_predictions": len(valid), "latency_ms": stats([r["elapsed_ms"] for r in valid]),
            "inference_ms": stats([r["inference_ms"] for r in valid]),
            "input_bytes": stats([r["input_bytes"] for r in valid]),
            "max_input_bytes": 1024, "threads_blas": 1, "workers": 1}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    trace = OUT / "requests.jsonl"
    phases = []
    with trace.open("w", encoding="utf-8") as log:
        for phase, version in (("release", 3), ("rollback", 2), ("restore", 3)):
            with server(version, log) as url:
                result = smoke(url, version)
                phases.append({"phase": phase, **result})
                if phase == "release":
                    exercise(url)
    for key in ("run_id", "sha256"):
        values = [p[key] for p in phases]
        check(values[0] == values[2] != values[1], "Не подтверждена смена модели")
    contents = trace.read_text(encoding="utf-8")
    check(not any(x in contents for x in ["INVALID_TEST_TOKEN", "player_id", *EXAMPLE]),
          "В журнал попал исходный ввод")
    summary = summarize(contents.splitlines())
    report = {"runtime": f"{platform.system()} {platform.machine()} · Python {platform.python_version()}",
              "server": "uvicorn loopback", "phases": phases, "monitoring": summary}
    output = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    (OUT / "summary.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
