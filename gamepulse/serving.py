"""Два зафиксированных снимка MLflow Registry для HTTP и проверки выпуска."""

import hashlib
import json
from pathlib import Path

import skops.io

from .cohorts import FEATURES_B

SERVING = Path(__file__).resolve().parents[1] / "serving"


def load_model(version: int):
    if type(version) is not int or version not in (2, 3):
        raise ValueError("GAMEPULSE_MODEL_VERSION должен быть 2 или 3")
    folder = SERVING / f"v{version}"
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    data = (folder / "model.skops").read_bytes()
    if (meta["model_version"] != version or meta["registry"] != "GamePulse-D1-retention"
            or hashlib.sha256(data).hexdigest() != meta["sha256"]):
        raise RuntimeError("Версия или контрольная сумма модели не совпадает с манифестом")
    model = skops.io.loads(data)
    if tuple(model.feature_names_in_) != FEATURES_B or list(model.classes_) != [0, 1]:
        raise RuntimeError("Неверный набор признаков или классов модели")
    return model, meta
