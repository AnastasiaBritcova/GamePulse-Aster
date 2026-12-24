"""Воспроизводимая симуляция первых трёх месяцев «Мастерской света»."""

import argparse
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from random import Random

import pandas as pd

from .data import LEVELS, FIELDS, WINDOW_END, validate_players

START = datetime(2026, 9, 1, tzinfo=UTC)
RELEASE = datetime(2026, 10, 13, tzinfo=UTC)
CUTOFF = datetime(2026, 12, 1, tzinfo=UTC)
PLAYERS = Path(__file__).resolve().parents[1] / "data" / "players.csv"
# В версии 1.1 меняется только базовая сложность пятого уровня.
LEVEL_5_LOGIT = {"1.0": 0.22, "1.1": -1.10}


def sigmoid(score: float) -> float:
    return 1 / (1 + math.exp(-score))


def play_sessions(rng: Random, interest: float, horizon: int) -> tuple[int, int, int, int]:
    """Суммируем активное время. Паузы и время после среза не учитываем."""
    count = active = start = 0
    while start < horizon:
        seconds = max(15, round(rng.lognormvariate(6.0 + 0.28 * interest, 0.68)))
        seconds = min(seconds, horizon - start)
        if not count:
            first = seconds
        end = start + seconds
        active += seconds
        count += 1
        again = sigmoid(0.2 + 0.8 * interest - 0.45 * (count - 1))
        if rng.random() >= again:
            break
        start += seconds + rng.randint(1800, 21600)
    return count, active, first, 86400 - end


def progress(rng, seconds, skill, interest, version):
    """Попытка заканчивается победой, исчерпанием ходов или уходом игрока."""
    budget = seconds - rng.randint(4, 45)
    wins = losses = unfinished = hints = bought = 0
    coins = 30
    details = []
    for level in LEVELS:
        tries, first, won = 0, "none", 0
        difficulty = LEVEL_5_LOGIT[version] if level == 5 else 2.55 - .34 * level
        extra = False
        while budget > 0:
            tries += 1
            took_hint = rng.random() < sigmoid(-1.75 - .5 * skill + .09 * level)
            hints += int(took_hint)
            budget -= rng.randint(14, 46) + 6 * level if not extra else rng.randint(5, 18)
            chance = sigmoid(difficulty + .58 * skill + .4 * took_hint + .1 * tries + .6 * extra)
            if budget < 0 or rng.random() < .045:
                outcome = "open"
                unfinished += 1
            elif rng.random() < chance:
                outcome = "win"
                won = 1
                wins += 1
                coins += 10
            else:
                outcome = "loss"
                losses += 1
            if tries == 1:
                first = outcome
            if won:
                break
            if budget <= 0:
                break
            extra = outcome == "loss" and coins >= 10 and rng.random() < sigmoid(-1.1 + .4 * interest)
            if extra:
                bought = 1
                coins -= 10
            elif rng.random() > sigmoid(.75 + .55 * interest - .28 * tries):
                budget = 0
        details.extend((tries, won, first))
        if not won:
            budget = 0
    return [wins, losses, unfinished, hints, bought], details


def returns(rng: Random, age: int, score: float) -> list[str]:
    """Каждый день моделируем новый запуск. Незавершённое окно остаётся пустым."""
    d1 = int(rng.random() < sigmoid(score - 0.98))
    d3 = int(rng.random() < sigmoid(score - 2.10 + 0.65 * d1))
    d7 = int(rng.random() < sigmoid(score - 2.94 + 0.30 * d1 + 0.80 * d3))
    return [str(flag) if age >= WINDOW_END[day] * 3600 else ""
            for day, flag in [(1, d1), (3, d3), (7, d7)]]


def generate_players(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Одна строка на игрока, все времена в UTC. Формат совпадает с demo.csv."""
    if n < 1:
        raise ValueError("Нужен хотя бы один игрок")
    rng = Random(seed)
    rows = []
    period = int((CUTOFF - START).total_seconds())
    cutoff = CUTOFF.strftime("%Y-%m-%dT%H:%M:%SZ")
    for i in range(n):
        first = START + timedelta(seconds=rng.randrange(period))
        age = int((CUTOFF - first).total_seconds())
        version = "1.0" if first < RELEASE else "1.1"
        # Скрытые различия игроков не попадают в CSV или в признаки модели.
        interest, skill = rng.gauss(0, 1), rng.gauss(0, 1)
        invited = int(rng.random() < .22)
        activity = play_sessions(rng, interest, min(age, 86400))
        sessions, seconds, _, idle = activity
        stats, levels = progress(rng, seconds, skill, interest, version)
        wins, losses, unfinished, hints, bought = stats
        # Это предположения симулятора. События после первых суток не входят в X.
        score = (.44 * interest + .21 * (sessions - 2) + .15 * math.log1p(seconds / 600)
                 + .36 * (1 - idle / 86400) + .18 * (wins - 3) - .22 * losses
                 - .45 * unfinished + .09 * hints + .86 * invited + .67 * bought)
        rows.append([f"p{i + 1:06d}", version, first.strftime("%Y-%m-%dT%H:%M:%SZ"),
                     cutoff, *activity, wins, losses, unfinished, hints, invited, bought,
                     *levels, *returns(rng, age, score)])
    return pd.DataFrame(rows, columns=FIELDS).sort_values(
        ["first_seen_at", "player_id"], ignore_index=True
    )


def comparison_cohorts(players: pd.DataFrame) -> pd.DataFrame:
    """По 35 дней регистраций с полными окнами D1, D3 и D7 с каждой стороны релиза."""
    span = timedelta(weeks=5)
    dates = players.first_seen_at
    cohort = players.loc[dates.between(RELEASE - span, RELEASE + span, inclusive="left")]
    if set(cohort.game_version) != {"1.0", "1.1"} or (cohort.age_hours < WINDOW_END[7]).any():
        raise ValueError("Для сценария нужны две версии и полное наблюдение до конца D7.")
    if not (cohort.game_version.eq("1.0") == cohort.first_seen_at.lt(RELEASE)).all():
        raise ValueError("Версии в файле не совпадают с датой обновления.")
    return cohort.sort_values("first_seen_at")


def save_csv(raw: pd.DataFrame, path: Path) -> None:
    """Повторный запуск с теми же данными безопасен для существующего файла."""
    content = raw.to_csv(index=False, lineterminator="\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == content:
        return
    with path.open("xb") as output:
        output.write(content)


def main():
    parser = argparse.ArgumentParser(description="Создание синтетической таблицы игроков")
    parser.add_argument("--n", type=int, default=10_000, help="Количество игроков")
    parser.add_argument("--seed", type=int, default=42, help="Начальное значение генератора")
    parser.add_argument("--output", type=Path, default=PLAYERS, help="Путь к CSV")
    args = parser.parse_args()
    try:
        raw = generate_players(args.n, args.seed)
        players = validate_players(raw)
        save_csv(raw, args.output)
    except FileExistsError:
        parser.error("Файл уже существует. Для нового набора укажите другой путь через --output.")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{args.output.name} · {len(players)} игроков · seed {args.seed}")
    for version, group in players.groupby("game_version"):
        print(f"Версия {version} · {len(group)} игроков")
    print(f"Известен исход D1 у {players.returned_d1.count()} игроков")
    print(f"Можно прогнозировать D1 для {players.age_hours.between(24, 48, inclusive='left').sum()} игроков")


if __name__ == "__main__":
    main()
