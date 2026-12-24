"""Восстановить разбор ошибок D1 из снимка v3 без переобучения или смены порога."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from gamepulse.cohorts import FEATURES_B, TARGET, split_by_time
from gamepulse.data import validate_players
from gamepulse.generate import generate_players
from gamepulse.serving import load_model

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reports" / "d1-v2"
OUT = ROOT / "artifacts" / "analysis"
BANDS = [f"{i}–{i + 20}%" for i in range(0, 100, 20)]


def analyze(test, probabilities):
    """Обе крайние ошибки, калибровка и срезы по числу побед."""
    p = np.asarray(probabilities, dtype=float)
    if (p.shape != (len(test),) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any()
            or not test.player_id.is_unique or not test[TARGET].isin([0, 1]).all()
            or test[TARGET].nunique() != 2):
        raise ValueError("Нужны уникальные игроки, оба исхода D1 и вероятность для каждой строки")
    rows = test[["player_id", *FEATURES_B]].copy()
    rows.insert(1, "actual_d1", test[TARGET].astype(int))
    rows.insert(2, "p_d1", p)
    # При равных прогнозах порядок исходных строк не влияет на выбор игрока.
    ranked = rows.sort_values(["p_d1", "player_id"])
    errors = pd.concat([ranked.loc[ranked.actual_d1 == 1].head(1),
                        ranked.loc[ranked.actual_d1 == 0].tail(1)], ignore_index=True)

    # Интервалы закрыты слева, последнее значение 1 также входит в верхнюю группу.
    indices = np.searchsorted([.2, .4, .6, .8], p, side="right")
    bands = rows.groupby(indices).agg(
        n=("player_id", "size"), mean_probability=("p_d1", "mean"), observed_d1=("actual_d1", "mean")
    ).reindex(range(5))
    bands["n"] = bands.n.fillna(0).astype(int)
    bands.insert(0, "probability_band", BANDS)

    rows["squared_error"] = (rows.p_d1 - rows.actual_d1) ** 2
    segments = rows.groupby("levels_completed").agg(
        n=("player_id", "size"), brier=("squared_error", "mean"),
        mean_probability=("p_d1", "mean"), observed_d1=("actual_d1", "mean")
    )
    summary = {
        "n": len(rows), "returned_d1": int(rows.actual_d1.sum()),
        "brier": round(float(rows.squared_error.mean()), 9),
        "weighted_absolute_calibration_gap": round(
            float((bands.n * (bands.mean_probability - bands.observed_d1).abs()).sum() / len(rows)), 9),
        "by_levels_completed": segments.round(9).to_dict(orient="index"),
    }
    return errors, bands, summary


def verify_csv(table, path):
    reference = pd.read_csv(path)
    try:
        pd.testing.assert_frame_equal(table.reset_index(drop=True), reference,
                                      check_dtype=False, check_exact=False, atol=1e-8, rtol=0)
    except AssertionError as exc:
        raise ValueError(f"Расхождение с {path.name} — {exc}") from exc


def reproduce():
    gate = json.loads((ROOT / "reports/service/gate.json").read_text(encoding="utf-8"))
    raw = generate_players(seed=gate["seed"])
    data_sha = hashlib.sha256(raw.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    if data_sha != gate["data_sha256"]:
        raise ValueError("Исходные данные расходятся с протоколом v2")
    test = split_by_time(validate_players(raw))["test"]
    model, meta = load_model(3)
    if meta["sha256"] != gate["packaged_model"]["sha256"] or meta["run_id"] != gate["packaged_model"]["run_id"]:
        raise ValueError("Модель отличается от проверенного снимка v3")
    p = model.predict_proba(test[list(FEATURES_B)])[:, 1]
    errors, bands, summary = analyze(test, p)
    if summary["n"] != gate["test"]["n"] or not math.isclose(
            summary["brier"], gate["test"]["brier"], abs_tol=1e-8):
        raise ValueError("Размер теста или Brier расходится с отчётом выпуска")
    verify_csv(errors, REFERENCE / "errors.csv")
    verify_csv(bands, REFERENCE / "calibration.csv")
    summary.update(protocol=gate["protocol"], data_sha256=data_sha, model_version=meta["model_version"],
                   model_sha256=meta["sha256"], run_id=meta["run_id"], references_match=True)
    return errors, bands, summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Отчёт об успехе прошлого запуска не должен подтверждать неудачный пересчёт.
    report = OUT / "summary.json"
    report.unlink(missing_ok=True)
    try:
        errors, bands, summary = reproduce()
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"Не удалось воспроизвести разбор ошибок — {exc}") from exc
    for table, name in [(errors, "errors.csv"), (bands, "calibration.csv")]:
        table.to_csv(OUT / name, index=False, float_format="%.9f", lineterminator="\n")
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(f"Воспроизведены обе таблицы v2. Игроков — {summary['n']}, Brier — {summary['brier']:.6f}.")


if __name__ == "__main__":
    main()
