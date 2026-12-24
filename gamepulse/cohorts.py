"""Группы по времени первой сессии и признаки для прогноза в конце первых суток."""

import pandas as pd

from .data import WINDOW_END, FEATURES_A, FEATURES_B

TARGET = "returned_d1"
VALID_START = pd.Timestamp("2026-11-03", tz="UTC")
TEST_START = pd.Timestamp("2026-11-19", tz="UTC")


def split_by_time(players: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Возвращает непересекающиеся группы из проверенного среза GamePulse."""
    first = players.first_seen_at
    duration = pd.Timedelta(hours=WINDOW_END[1])
    ready = first + duration
    # На границе периодов оставляем полные 48 часов для наблюдения D1.
    validation = first.between(VALID_START, TEST_START - duration, inclusive="left")
    eligible = players.age_hours.ge(WINDOW_END[1]) & players[TARGET].notna()
    masks = {
        "train": eligible & ready.lt(VALID_START),
        "validation": eligible & validation,
        "test": eligible & first.ge(TEST_START),
        "predict": players.age_hours.between(24, WINDOW_END[1], inclusive="left"),
        "early": players.age_hours.lt(24),
    }
    masks["gap"] = eligible & ~(masks["train"] | masks["validation"] | masks["test"])
    return {name: players.loc[mask].copy() for name, mask in masks.items()}
