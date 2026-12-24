"""Повтор протокола v2 для упакованной модели. Не меняет реестр и рабочую версию."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from gamepulse.cohorts import TARGET, split_by_time
from gamepulse.data import load_players
from gamepulse.generate import generate_players, save_csv
from gamepulse.model import CASES, FEATURES, SEED, check_examples, make_model
from gamepulse.serving import load_model
from scripts.check_lineage import check_revalidation
from gamepulse.train import DATA_SHA, ROOT, choose, fingerprint, passes_final, scores, sha, write_json


def verify_splits(groups, players):
    ids = pd.concat([group.player_id for group in groups.values()])
    if not ids.is_unique or set(ids) != set(players.player_id):
        raise ValueError("Найдены пересечения или потеря игроков при разбиении")
    for name in ("train", "validation", "test"):
        group = groups[name]
        if group.empty or group.age_hours.lt(48).any() or group[TARGET].isna().any():
            raise ValueError(f"Неполное наблюдение D1 в {name}")
    for before, after in (("train", "validation"), ("validation", "test")):
        if groups[before].first_seen_at.max() + pd.Timedelta(hours=48) >= groups[after].first_seen_at.min():
            raise ValueError("Окно D1 пересекает границу выборок")


def count_checks(model):
    checks = check_examples(model)
    if len(checks) != 12 or not all(case["passed"] for case in checks):
        raise ValueError("Не пройдены 12 проверок интерфейса v2")
    return len(checks)


def evaluate(constant_control=False):
    # Порог и ответ валидации опубликованы до финального теста.
    reference = json.loads((ROOT / "reports/service/selection-v3.json").read_text(encoding="utf-8"))
    repeat = check_revalidation(ROOT)
    if fingerprint() != repeat["code_sha256"] or reference["code_sha256"] != repeat["code_sha256"]:
        raise ValueError("Код или протокол отличаются от проверенного повтора обучения")
    if sha(CASES) != reference["eval_sha256"]:
        raise ValueError("Изменён набор примеров или протокол v2")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "players.csv"
        save_csv(generate_players(seed=SEED), path)
        if sha(path) != DATA_SHA or DATA_SHA != reference["data_sha256"]:
            raise ValueError("Данные не совпадают с версией v2")
        players = load_players(path)
    groups = split_by_time(players)
    verify_splits(groups, players)
    sizes = {name: len(g) for name, g in groups.items()}
    if sizes != reference["split_sizes"]:
        raise ValueError("Размеры выборок отличаются от протокола v2")

    train, valid = groups["train"], groups["validation"]
    y = train[TARGET].astype(int)
    constant = float(y.mean())
    validation, predictions = {}, {}
    for key, columns in FEATURES.items():
        if list(columns) != reference["models"][key]["features"]:
            raise ValueError(f"Изменён список признаков {key}")
        model = make_model(key).fit(train[list(columns)], y)
        predictions[key] = model.predict_proba(valid[list(columns)])[:, 1]
        row = scores(valid[TARGET].astype(int), predictions[key], constant)
        row["checks_passed"] = count_checks(model)
        validation[key] = row

    winner = choose(validation)
    limit = reference["brier_limit"]
    if winner != "B" or winner != reference["selected"]:
        raise ValueError("Выбор B не подтверждён на валидации")
    if (abs(limit - validation["A"]["constant_brier"]) > 1e-12
            or limit != reference["baseline"]["brier"]
            or reference["constant_probability"] != constant):
        raise ValueError("Не воспроизведён порог допуска")
    packaged, metadata = load_model(3)
    checks = count_checks(packaged)
    cols = list(FEATURES[winner])
    error = float(np.max(np.abs(packaged.predict_proba(valid[cols])[:, 1] - predictions[winner])))
    # Допускаем округление при вычислениях на разных CPU и реализациях BLAS.
    if not np.isfinite(error) or error > 1e-6:
        raise ValueError("Прогнозы артефакта не совпадают с повторным обучением")

    test = groups["test"]
    target = test[TARGET].astype(int)
    control = scores(target, np.full(len(test), constant), constant)
    control["passed"] = passes_final(control, limit)
    if control["passed"]:
        raise ValueError("Проверка ошибочно допустила Baseline к выпуску")
    result = control if constant_control else scores(target, packaged.predict_proba(test[cols])[:, 1], constant)
    passed = passes_final(result, limit)
    return {
        "protocol": "v2", "seed": SEED, "data_sha256": DATA_SHA, "eval_sha256": sha(CASES),
        "split_sizes": sizes, "validation": validation, "selected": winner,
        "packaged_model": metadata, "checks_passed": checks, "validation_max_abs_error": error,
        "brier_limit": limit, "constant_control": control, "test": result,
        "evaluated": "Baseline" if constant_control else winner, "passed": passed,
        "reason": "Ошибка ниже обеих границ" if passed else "Ошибка достигла хотя бы одной границы",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-control", action="store_true",
                        help="Проверить блокировку выпуска для Baseline на тестовой выборке")
    parser.add_argument("--constant-control", dest="baseline_control", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    name = "gate-blocked.json" if args.baseline_control else "gate.json"
    output = ROOT / "artifacts" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = evaluate(args.baseline_control)
    except Exception as exc:
        report = {"passed": False, "reason": f"{type(exc).__name__} — {exc}"}
    write_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
