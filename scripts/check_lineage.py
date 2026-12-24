"""Связать свежую проверку API с двумя зафиксированными выпусками MLflow без доступа к БД."""

import hashlib
import json
import math
from pathlib import Path

from gamepulse.model import FEATURES, SEED

ROOT = Path(__file__).resolve().parents[1]
PHASES = (("release", 3), ("rollback", 2), ("restore", 3))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def match(source, record, **expected):
    for key, value in expected.items():
        actual = record.get(key)
        # Допускаем различия вычислений между CPU, но не в номерах версий и ID.
        ok = type(actual) is type(value) and (
            math.isclose(actual, value, abs_tol=1e-6, rel_tol=0) if isinstance(value, float)
            else actual == value)
        require(key in record and ok, f"{source} — расходится поле {key}")


def check_revalidation(root):
    """Сверяем повтор с выпуском, сохраняя исходные хеши и ID запусков MLflow."""
    evidence = read(root / "reports/airflow/reproducibility.json")
    repeat = evidence["revalidation"]
    match("Повтор оценки", repeat, protocol_sha256=sha(root / "eval/protocol.md"),
          selection_sha256=sha(root / "reports/service/selection-v3.json"),
          split_sha256=evidence["original_sha256"]["split.csv"],
          prediction_sha256=evidence["identical_prediction_sha256"])
    selection = read(root / "reports/service/selection-v3.json")
    match("Протокол обучения", selection, protocol_sha256=repeat["protocol_sha256"],
          code_sha256=repeat["code_sha256"])
    return repeat


def check_training(root, gate):
    selection = read(root / "reports/service/selection-v3.json")
    match("Выбор MLflow", selection, protocol="v2", selected="B", seed=SEED,
          git_ref="refs/tags/v2.0.0",
          eval_sha256=sha(root / "eval/ml_cases.jsonl"))
    match("Проверка допуска", gate, passed=True, evaluated="B", checks_passed=12,
          **{k: selection[k] for k in ("protocol", "seed", "eval_sha256", "data_sha256",
                                       "split_sizes", "selected", "brier_limit")})
    for key, cols in FEATURES.items():
        model = selection["models"][key]
        match(f"Признаки {key}", model, features=list(cols), checks_passed=12)
        match(f"Валидация {key}", gate["validation"][key], n=selection["split_sizes"]["validation"],
              brier=model["brier"], constant_brier=model["constant_brier"], checks_passed=12)
    check_revalidation(root)
    match("Baseline", selection["baseline"], brier=gate["brier_limit"],
          mean_probability=selection["constant_probability"], n=selection["split_sizes"]["validation"])
    result = gate["test"]
    match("Тестовая выборка", result, n=selection["split_sizes"]["test"])
    require(result["brier"] < min(gate["brier_limit"], result["constant_brier"]),
            "Тестовая ошибка модели достигла порога допуска")
    return selection


def check_packages(root, gate, selection):
    airflow = root / "reports/airflow"
    runs = read(airflow / "runs.json")
    repeat = read(airflow / "reproducibility.json")
    # Оба локальных выпуска привязаны к отдельным запускам обучения.
    archived = read(root / "reports/service/summary.json")["phases"]
    versions = {}
    for version, batch in ((2, repeat["first_batch"]), (3, repeat["repeat_batch"])):
        label = f"v{version}"
        sources = [row for row in runs if row["batch"] == batch]
        require(len(sources) == 1, f"{label} — нет однозначного запуска Airflow")
        run = sources[0]
        match(f"Airflow {label}", run, state="success", scenario="normal", after=str(version),
              before="2" if version == 3 else None,
              sizes=selection["split_sizes"], split_sha256=repeat["original_sha256"]["split.csv"],
              limit=gate["brier_limit"], brier=gate["test"]["brier"],
              **{k: selection[k] for k in ("git_ref", "code_sha256", "seed", "data_sha256")})
        match(f"Задачи {label}", run["tasks"], validate="success", publish="success")
        run_id = run["mlflow"]["B"]
        training = read(root / f"reports/service/selection-{label}.json")
        match("Запуск Baseline", training["baseline"], run_id=run["mlflow"]["Baseline"])
        require(len(set(run["mlflow"].values())) == 3, "MLflow ожидает отдельные запуски Baseline, A и B")
        decision = read(airflow / batch / "decision.json")
        release = read(airflow / batch / "release.json")
        folder = root / "serving" / label
        manifest = read(folder / "manifest.json")
        match(f"Манифест {label}", manifest, model_version=version, run_id=run_id,
              sha256=sha(folder / "model.skops"), registry="GamePulse-D1-retention")
        match(f"Архив API {label}", archived[1 if version == 2 else 0], **manifest)
        if version == 3:
            selection_hash = sha(root / "reports/service/selection-v3.json")
            match("MLflow v3", selection["models"]["B"], run_id=run_id,
                  model_uri="models:/" + manifest["model_id"])
            match("MLflow A", selection["models"]["A"], run_id=run["mlflow"]["A"])
            match("Упакованная модель", gate["packaged_model"], **manifest)
        else:
            previous = root / "reports/service/selection-v2.json"
            selection_hash = sha(previous)
            require(selection_hash == repeat["original_sha256"][f"models/{batch}/selection.json"],
                    "Изменён файл выбора v2")
            match("MLflow v2", read(previous)["models"]["B"], run_id=run_id,
                  model_uri="models:/" + manifest["model_id"], features=list(FEATURES["B"]))
        match(f"Допуск {label}", decision, scenario="normal", passed=True, limit=run["limit"],
              test_sha256=repeat["identical_prediction_sha256"]["final/test.csv"])
        match(f"Решение {label}", decision["result"], passed=True, selected="B", run_id=run_id,
              selection_sha256=selection_hash, n=selection["split_sizes"]["test"],
              brier=run["brier"], constant_brier=gate["test"]["constant_brier"])
        match(f"Публикация {label}", release, batch=batch, before=run["before"], after=str(version), run_id=run_id,
              alias="champion", model=f"models:/{manifest['registry']}/{version}", smoke_case="case02")
        versions[version] = (batch, manifest, release["p_d1"])
    require(versions[2][1]["run_id"] != versions[3][1]["run_id"], "Откат ведёт к тому же run_id")
    return versions


def check_requests(service, versions):
    summary = read(service / "summary.json")
    rows = {}
    # check_release последовательно запускает три процесса, и в каждом первом
    # запросе /predict проверяет case02. Не перепутаем выпуск и возврат на v3.
    starts = []
    for line in (service / "requests.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rid = row["request_id"]
        require(rid and rid not in rows, "Пустой или повторный request_id в журнале")
        version = row["model_version"]
        require(version in versions, "Неизвестная версия в журнале")
        match("Журнал API", row, run_id=versions[version][1]["run_id"])
        if row["path"] == "/predict" and (not starts or starts[-1][0] != version):
            starts.append((version, rid))
        rows[rid] = row
    match("Число записей в журнале", summary["monitoring"], requests=len(rows))
    phases = []
    require(len(summary["phases"]) == len(PHASES), "Нужны выпуск, откат и восстановление")
    for result, (phase, version) in zip(summary["phases"], PHASES):
        batch, manifest, expected = versions[version]
        match(phase, result, phase=phase, health="ok", case="case02", p_d1=expected, **manifest)
        rid = result["request_id"]
        require(rid in rows, f"{phase} — request_id повторяется или отсутствует в журнале")
        require(starts and starts.pop(0) == (version, rid),
                f"{phase} — request_id не соответствует началу этапа в журнале")
        row = rows.pop(rid)
        match(f"Журнал {phase}", row, path="/predict", status=200, model_version=version,
              run_id=manifest["run_id"], p_d1=result["p_d1"])
        phases.append({"batch": batch, "phase": phase, **manifest, "request_id": rid, "p_d1": result["p_d1"]})
    require(not starts, "Лишние переключения модели в журнале")
    return phases


def verify(root):
    gate = read(root / "artifacts/gate.json")
    selection = check_training(root, gate)
    versions = check_packages(root, gate, selection)
    phases = check_requests(root / "artifacts/service", versions)
    return {"passed": True, "training_git_ref": selection["git_ref"],
            "data_sha256": selection["data_sha256"], "eval_sha256": selection["eval_sha256"],
            "features": selection["models"]["B"]["features"], "brier": gate["test"]["brier"],
            "phases": phases}


def main():
    try:
        report = verify(ROOT)
    except FileNotFoundError as exc:
        report = {"passed": False, "reason": f"Нет файла {Path(exc.filename).name}. "
                  "Проверьте комплект отчётов и выполните scripts.check_gate и scripts.check_release."}
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, OSError) as exc:
        report = {"passed": False, "reason": f"Не подтверждено происхождение модели. {exc}"}
    output = ROOT / "artifacts/lineage.json"
    output.parent.mkdir(exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
