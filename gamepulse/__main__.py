"""Запуск из корневой папки проекта: python -m gamepulse."""

import argparse
from pathlib import Path

from .data import LEVELS, load_players
from .generate import PLAYERS, RELEASE, comparison_cohorts
from .metrics import Metric, calculate

DEMO = Path(__file__).resolve().parents[1] / "data" / "demo.csv"


def number(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def display(metric: Metric) -> str:
    if metric.value is None:
        return "нет данных"
    if metric.percent:
        return f"{number(100 * metric.value)}% ({metric.numerator}/{metric.denominator})"
    return number(metric.value)


def difference(before: Metric, after: Metric) -> str:
    if before.value is None or after.value is None:
        return "нет данных"
    delta = (after.value - before.value) * (100 if before.percent else 1)
    rounded = round(delta, 2)
    prefix = "+" if rounded > 0 else ""
    unit = " п. п." if before.percent else ""
    return prefix + number(rounded or 0) + unit


def main():
    parser = argparse.ArgumentParser(description="GamePulse AI · сравнение игровых метрик")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--csv", type=Path, default=DEMO, help="Все строки выбранного CSV")
    source.add_argument("--scenario", action="store_true",
                        help="Сравнить пять недель до и после релиза в players.csv")
    parser.add_argument("--level", type=int, choices=LEVELS, default=5, help="Номер уровня")
    args = parser.parse_args()
    path = PLAYERS if args.scenario else args.csv
    if args.scenario and not path.exists():
        parser.error("Сначала создайте players.csv командой python -m gamepulse.generate")
    try:
        players = load_players(path)
        if args.scenario:
            players = comparison_cohorts(players)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    reports = {version: calculate(group, args.level)
               for version, group in players.groupby("game_version", sort=False)}
    if len(reports) > 2:
        parser.error("Для сравнения выберите в CSV одну или две версии игры.")
    print(f"GamePulse AI  ·  {path.name}  ·  Уровень {args.level}")
    if args.scenario:
        print(f"Синтетические данные · По 5 недель до и после релиза {RELEASE:%d.%m.%Y}")
    elif path.resolve() == DEMO:
        print("«Мастерская света» · Учебный пример на вымышленных данных")
    titles = [f"Версия {version}" for version in reports]
    compare = len(reports) == 2
    rows = list(zip(*(report.values() for report in reports.values())))
    widths = [max(len(title), *(len(display(m)) for m in report.values())) + 2
              for title, report in zip(titles, reports.values())]
    heading = f"{'Метрика':<24}" + "".join(t.rjust(w) for t, w in zip(titles, widths))
    if compare:
        heading += f"{'Разница':>14}"
    print(heading)
    print("─" * len(heading))
    for row in rows:
        line = f"{row[0].label:<24}" + "".join(display(m).rjust(w) for m, w in zip(row, widths))
        if compare:
            line += f"{difference(*row):>14}"
        print(line)


if __name__ == "__main__":
    main()
