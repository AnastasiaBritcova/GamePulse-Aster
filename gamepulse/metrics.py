"""Расчёт по одной версии игры. Доли храним без округления."""

from dataclasses import dataclass

import pandas as pd

from .data import LEVELS, WINDOW_END


@dataclass(frozen=True)
class Metric:
    label: str
    numerator: float
    denominator: int = 1
    percent: bool = False

    @property
    def value(self):
        return self.numerator / self.denominator if self.denominator else None


def calculate(frame: pd.DataFrame, level: int = 5) -> dict[str, Metric]:
    if level not in LEVELS:
        raise ValueError("Выберите уровень от 1 до 10")
    if frame.game_version.nunique() > 1:
        raise ValueError("Считайте метрики отдельно для каждой версии игры")

    result = {"new_players": Metric("Новые игроки", len(frame))}
    for day, end in WINDOW_END.items():
        group = frame.loc[frame.age_hours >= end]
        returned = int(group[f"returned_d{day}"].sum())
        result[f"retention_d{day}"] = Metric(f"Retention D{day}", returned, len(group), True)

    # Для остальных метрик нужны полные первые сутки каждого игрока.
    players = frame.loc[frame.age_hours >= 24]
    n = len(players)
    sessions = int(players.sessions_24h.sum())
    minutes = players.play_seconds_24h.sum() / 60
    multi = int((players.sessions_24h >= 2).sum())
    attempts = players[f"l{level}_attempts"]
    first = players[f"l{level}_first_result"]
    started = int((attempts > 0).sum())
    wins = int(players[f"l{level}_completed"].sum())
    losses = first == "loss"
    retries = int((losses & (attempts >= 2)).sum())

    result.update({
        "sessions_per_player": Metric("Сессии на игрока", sessions, n),
        "session_minutes": Metric("Длина сессии, мин", minutes, sessions),
        "minutes_per_player": Metric("Минут на игрока", minutes, n),
        "multi_session": Metric("Повторная сессия", multi, n, True),
        "started": Metric("Начали уровень", started),
        "reach": Metric("Охват уровня", started, n, True),
        "completed": Metric("Прошли уровень", wins),
        "completion": Metric("Конверсия прохождения", wins, started, True),
        "attempts": Metric("Попытки на игрока", int(attempts.sum()), started),
        "first_win": Metric("Победа с первой попытки", int((first == "win").sum()), started, True),
        "retry": Metric("Повтор после поражения", retries, int(losses.sum()), True),
    })
    return result
