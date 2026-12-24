"""Наблюдение за /predict и отдельный воспроизводимый разбор отложенных меток D1."""

import hashlib
import json
import math
from collections import deque
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd

from .cohorts import FEATURES_B, TARGET, split_by_time
from .data import validate_players
from .generate import generate_players

APP_VERSION = "v2.0"
REFERENCE = json.loads(Path(__file__).with_name("monitor_reference.json").read_text())
WINDOW = 500
TRAFFIC = 100


def percentile(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1] if values else None


class Traffic:
    """До двух окон в текущем процессе. Не храним тела запросов и ID игроков."""

    def __init__(self):
        self._rows = deque(maxlen=2 * TRAFFIC)
        self._lock = Lock()

    def add(self, status, elapsed_ms):
        with self._lock:
            self._rows.append((status, elapsed_ms))

    def snapshot(self):
        with self._lock:
            rows = list(self._rows)
        current, earlier = rows[-TRAFFIC:], rows[:-TRAFFIC]
        delays = [ms for status, ms in current if status == 200]
        prev = [ms for status, ms in earlier if status == 200]
        bad = sum(400 <= s < 500 for s, _ in current)
        failed = sum(s >= 500 for s, _ in current)
        alerts = []
        if len(current) == TRAFFIC:
            if failed / TRAFFIC > .01:
                alerts.append("5xx")
            if bad / TRAFFIC > .05:
                alerts.append("4xx")
        if (len(earlier) == TRAFFIC and prev and delays
                and percentile(prev) > 100 and percentile(delays) > 100):
            alerts.append("p95")
        return {"requests": len(current), "window": TRAFFIC, "ok": len(delays),
                "client_errors": bad, "server_errors": failed,
                "p95_ms": percentile(delays), "alerts": alerts}


def quality_window(predictions, labels, *, size=WINDOW):
    """Соединяем записи одной версии по ключу. Повторные и неполные окна не удваивают вес."""
    if predictions.request_id.duplicated().any() or labels.request_id.duplicated().any():
        raise ValueError("Повторный идентификатор запроса")
    joined = predictions.merge(labels, on="request_id", validate="one_to_one")
    mature = joined.loc[(joined.age_hours >= 48) & joined[TARGET].notna()]
    if (not mature[TARGET].isin([0, 1]).all() or not mature.p_d1.between(0, 1).all()
            or mature[["player_id", "first_seen_at"]].isna().any().any()):
        raise ValueError("Неверная метка или прогноз D1")
    ready = (mature.sort_values(["first_seen_at", "player_id", "request_id"])
             .drop_duplicates("player_id", keep="last").tail(size))
    if len(ready) < size:
        return {"status": "pending", "n": len(ready), "brier": None}
    actual = ready[TARGET].to_numpy(dtype=float)
    brier = float(np.mean((ready.p_d1.to_numpy(dtype=float) - actual) ** 2))
    baseline = float(np.mean((REFERENCE["constant_probability"] - actual) ** 2))
    failures = []
    if brier >= REFERENCE["brier_limit"]:
        failures.append("limit")
    if brier >= baseline:
        failures.append("baseline")
    return {"status": "alert" if failures else "ok", "n": len(ready), "brier": brier,
            "baseline": baseline, "reasons": failures}


def replay(model):
    """Прогнозы готового снимка, метки из исходного синтетического среза. Без обучения."""
    raw = generate_players(seed=REFERENCE["seed"])
    if hashlib.sha256(raw.to_csv(index=False, lineterminator="\n").encode()).hexdigest() != REFERENCE["data_sha256"]:
        raise ValueError("Исходный набор изменился")
    test = split_by_time(validate_players(raw))["test"].sort_values(["first_seen_at", "player_id"])
    probabilities = model.predict_proba(test[list(FEATURES_B)])[:, 1]
    labels = test[["player_id", "first_seen_at", "age_hours", TARGET]].copy()
    labels["request_id"] = np.arange(len(test))
    predictions = pd.DataFrame({"request_id": labels.request_id, "p_d1": probabilities})
    normal = quality_window(predictions, labels)
    # Перепутаны только соответствия внутри последнего окна. Повреждаем копию.
    sample = predictions.tail(WINDOW).copy()
    shuffled = sample.iloc[::-1].copy()
    wrong = shuffled.copy()
    wrong["request_id"] = sample.request_id.to_numpy()
    degraded = quality_window(wrong, labels)
    restored = quality_window(shuffled, labels)
    return {"source": "synthetic_replay", "limit": REFERENCE["brier_limit"],
            "test_n": len(test), "test_brier": float(np.mean((probabilities-test[TARGET].to_numpy(float))**2)),
            "from": labels.first_seen_at.iloc[-WINDOW].isoformat(),
            "to": labels.first_seen_at.iloc[-1].isoformat(),
            "normal": normal, "degraded": degraded, "restored": restored}
