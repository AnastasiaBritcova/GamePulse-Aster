"""Схема players.csv v2. Входные даты указаны в UTC."""

from pathlib import Path

import pandas as pd

LEVELS = tuple(range(1, 11))
FEATURES_A = ("sessions_24h", "play_seconds_24h", "first_session_seconds", "inactive_seconds")
FEATURES_B = FEATURES_A + ("levels_completed", "losses", "unfinished_attempts", "hints_used",
                           "invited_by_friend", "bought_moves")
WINDOW_END = {1: 48, 3: 96, 7: 192}
FIELDS = [
    "player_id", "game_version", "first_seen_at", "data_until",
    *FEATURES_B,
    *(f"l{n}_{key}" for n in LEVELS for key in ("attempts", "completed", "first_result")),
    *(f"returned_d{day}" for day in WINDOW_END),
]


def validate_input(values: dict) -> None:
    """Один профиль на конец первых суток. Сессии разделены перерывом хотя бы в секунду."""
    if not isinstance(values, dict) or set(values) != set(FEATURES_B):
        raise ValueError("Нужны ровно десять признаков первых суток")
    if any(type(v) is not int or v < 0 for v in values.values()):
        raise ValueError("Используйте целые неотрицательные числа")
    sessions, total, first, idle, wins, losses, open_count, hints, invited, bought = (
        values[k] for k in FEATURES_B
    )
    if sessions < 1 or first < 1 or total < first + sessions - 1:
        raise ValueError("Проверьте длительность первой сессии и общее время игры")
    if sessions == 1 and (first != total or total + idle != 86400):
        raise ValueError("Для одной сессии всё время игры приходится на первую сессию")
    if total + idle + sessions - 1 > 86400:
        raise ValueError("Игра и перерывы должны укладываться в 24 часа")
    if wins > len(LEVELS) or max(invited, bought) > 1:
        raise ValueError("Допустимы 0–10 побед и значения 0 или 1 для двух флагов")
    if bought and not losses:
        raise ValueError("Дополнительные ходы доступны только после исчерпания ходов")
    attempts = wins + losses + open_count
    if bought and attempts < 2:
        raise ValueError("После покупки ходов укажите результат продолжения или прерванную попытку")
    if hints > attempts:
        raise ValueError("Попыток с подсказкой не может быть больше общего числа попыток")
    if attempts > total:
        raise ValueError("Проверьте число попыток и подсказок за это время")


def load_players(path: Path) -> pd.DataFrame:
    # Строковый тип сохраняет версии вроде 1.10 и идентификаторы с ведущими нулями.
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    return validate_players(raw)


def validate_players(raw: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(FIELDS) - set(raw.columns))
    if missing:
        raise ValueError("Не хватает полей " + ", ".join(missing))
    if raw.empty:
        raise ValueError("В таблице нет игроков")
    df = raw[FIELDS].copy().reset_index(drop=True)

    def check(valid, message):
        bad = ~valid.fillna(False)
        if bad.any():
            raise ValueError(f"Строка {bad.idxmax() + 2} — {message}")

    for col in ("player_id", "game_version"):
        df[col] = df[col].astype("string").str.strip()
        check(df[col].ne(""), f"не заполнено поле {col}")
    check(~df.player_id.duplicated(), "повторяется player_id")

    for col in ("first_seen_at", "data_until"):
        df[col] = pd.to_datetime(df[col], utc=True, format="ISO8601", errors="coerce")
        check(df[col].notna(), f"неверная дата в {col}")
    df["age_hours"] = (df.data_until - df.first_seen_at).dt.total_seconds() / 3600
    check(df.age_hours >= 0, "конец наблюдения раньше первого входа")

    for col in (*FEATURES_B, *(f"l{n}_{k}" for n in LEVELS for k in ("attempts", "completed"))):
        values = pd.to_numeric(df[col], errors="coerce")
        check((values >= 0) & (values % 1 == 0), f"{col} должно быть целым и неотрицательным")
        df[col] = values.astype("int64")
    check(df.sessions_24h >= 1, "первый вход требует хотя бы одной сессии")
    check(df.play_seconds_24h <= 86400, "игровое время за сутки превышает 24 часа")
    check(df.play_seconds_24h <= (df.data_until - df.first_seen_at).dt.total_seconds(),
          "игровое время больше периода наблюдения")

    for line, row in enumerate(df[list(FEATURES_B)].itertuples(index=False, name=None), 2):
        try:
            validate_input(dict(zip(FEATURES_B, row)))
        except ValueError as exc:
            raise ValueError(f"Строка {line} — {exc}") from exc

    for level in LEVELS:
        tries = df[f"l{level}_attempts"]
        wins = df[f"l{level}_completed"]
        first = df[f"l{level}_first_result"]
        valid = (
            ((first == "none") & (tries == 0) & (wins == 0))
            | ((first == "open") & wins.isin([0, 1]) & (tries > wins))
            | ((first == "win") & (tries == 1) & (wins == 1))
            | ((first == "loss") & wins.isin([0, 1]) & (tries > wins))
        )
        check(valid, f"попытки и результат уровня {level} противоречат друг другу")
        if level > 1:
            check((tries == 0) | (df[f"l{level-1}_completed"] == 1), "нарушен порядок уровней")
    check(df.levels_completed == sum(df[f"l{n}_completed"] for n in LEVELS), "проверьте победы")
    check(df.levels_completed + df.losses + df.unfinished_attempts ==
          sum(df[f"l{n}_attempts"] for n in LEVELS), "не сходится число попыток")
    for kind, count in (("loss", df.losses), ("open", df.unfinished_attempts)):
        check(count >= sum(df[f"l{n}_first_result"].eq(kind).astype(int) for n in LEVELS),
              "первые исходы не совпадают с итогами дня")

    for day, end in WINDOW_END.items():
        col = f"returned_d{day}"
        flags = df[col].astype("string").fillna("").str.strip()
        mature = df.age_hours >= end
        check(~mature | flags.isin(["0", "1"]), f"ожидалось 0 или 1 в {col}")
        check(mature | flags.eq(""), f"период D{day} ещё не завершён, оставьте поле пустым")
        df[col] = pd.to_numeric(flags.replace("", pd.NA)).astype("Int8")
    return df
