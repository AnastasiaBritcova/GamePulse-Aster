"""Два прогноза D1 и проверки общего входа до вызова модели."""

import json
import math
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES_A, FEATURES_B, validate_input

SEED = 42
FEATURES = {"A": FEATURES_A, "B": FEATURES_B}
CASES = Path(__file__).resolve().parents[1] / "eval" / "ml_cases.jsonl"


def make_model(name: str) -> Pipeline:
    if name not in FEATURES:
        raise ValueError("Неизвестная модель")
    return Pipeline([
        ("features", StandardScaler()),
        ("classifier", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=SEED)),
    ])


def predict_one(model: Pipeline, values: dict) -> float:
    validate_input(values)
    x = pd.DataFrame([values], columns=model.feature_names_in_)
    probability = float(model.predict_proba(x)[0, 1])
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise RuntimeError("Модель вернула некорректную вероятность")
    return probability


def check_examples(model: Pipeline) -> list[dict]:
    """Отклонение валидатором и ошибка самого предсказания учитываются отдельно."""
    results = []
    for line in CASES.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        try:
            validate_input(case["input"])
        except ValueError:
            actual, probability = "reject", None
        else:
            actual, probability = "probability", predict_one(model, case["input"])
        results.append({"id": case["id"], "category": case["category"], "actual": actual,
                        "p_d1": probability, "passed": actual == case["expected"]})
    return results
