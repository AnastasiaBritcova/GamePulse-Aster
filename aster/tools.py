"""Инструменты чтения. Текст, который видит аналитик, строится из результатов вычислений."""
import csv
import re
from functools import lru_cache
from pathlib import Path

from gamepulse.model import predict_one
from . import ROOT

METRICS = ROOT / "reports/d1-v2/game_metrics.csv"
BOOK = Path(__file__).with_name("handbook.md")


def pct(p):
    return f"{100 * p:.2f}%".replace(".", ",")


def points(p):
    return f"{100 * p:+.2f}".replace(".", ",").replace("-", "−") + " п. п."


@lru_cache(maxsize=1)
def metrics():
    with METRICS.open(encoding="utf-8") as f:
        rows = {(r.pop("game_version"), int(r.pop("level"))):
                {k: float(v) for k, v in r.items()} for r in csv.DictReader(f)}
    if set(rows) != {(v, n) for v in ("1.0", "1.1") for n in range(1, 11)}:
        raise ValueError("Нет полного сравнения двух версий")
    return rows


def pair(key, n=1):
    a, b = (metrics()[v, n][key] for v in ("1.0", "1.1"))
    return a, b, b - a


def retention(day):
    a, b, diff = pair(f"retention_d{day}")
    return {"day": day, "before": a, "after": b, "delta": diff,
            "text": f"D{day} в версии 1.0 — {pct(a)}, в 1.1 — {pct(b)} ({points(diff)})."}


def scan():
    deltas = [pair("completion", n)[2] for n in range(1, 11)]
    return {"level": deltas.index(min(deltas)) + 1, "checked": len(deltas),
            "delta": min(deltas)}


def inspect_level(n):
    a, b, diff = pair("completion", n)
    r1, r2, _ = pair("reach", n)
    x, y, _ = pair("started", n)
    w, z, _ = pair("completed", n)
    text = (f"Уровень {n}. В версии 1.0 его прошли {int(w)} из {int(x)} начавших ({pct(a)}), "
            f"в 1.1 — {int(z)} из {int(y)} ({pct(b)}). Разница {points(diff)} "
            f"Охват уровня — {pct(r1)} и {pct(r2)} соответственно.")
    return {"level": n, "before": a, "after": b, "delta": diff, "text": text}


def forecast(model, profile):
    p = predict_one(model, profile)
    invitation = "по приглашению" if profile["invited_by_friend"] else "без приглашения"
    purchase = "с покупкой ходов" if profile["bought_moves"] else "без покупки ходов"
    return {"p_d1": p, "text": f"Прогноз D1 по текущей форме — {pct(p)}. "
            f"Пройдено уровней — {profile['levels_completed']}, {invitation}, {purchase}. "
            "Параметры формы не менялись."}


def simulate(model, profile, change):
    left, right = profile.copy(), profile.copy()
    if change.get("outcomes"):
        n = min(9, profile["levels_completed"])
        losses = max(1, profile["losses"])
        left.update(levels_completed=n, losses=losses + 1)
        right.update(levels_completed=n + 1, losses=losses)
        labels = (f"Уровень {n+1}. Без победы", "Победа со второй попытки")
    else:
        right.update(change)
        field, value = next(iter(change.items()))
        labels = ("Сейчас", {"levels_completed": f"Пройдено уровней — {value}",
                              "invited_by_friend": "По приглашению" if value else "Без приглашения",
                              "bought_moves": "С покупкой ходов" if value else "Без покупки ходов"}[field])
    a, b = (predict_one(model, row) for row in (left, right))
    return {"before": a, "after": b, "delta": b-a, "change": change,
            "text": f"{labels[0]} — {pct(a)}. {labels[1]} — {pct(b)}. "
                    f"Разница {points(b-a)} Это сравнение прогнозов, причинный эффект не доказан."}


def terms(text):
    return {w[:5] for w in re.findall(r"[a-z0-9]+|[а-я]+", text.lower().replace("ё", "е"))
            if len(w) >= 2 and w not in {"как", "что", "это", "игрока", "или", "для", "такое",
                                         "при", "среди", "мне", "кто", "почему", "игры", "игре"}}


def handbook():
    """Одни и те же разделы для оглавления, ссылок по номеру и поиска."""
    sections = []
    for part in re.split(r"(?m)^##[ \t]+", BOOK.read_text(encoding="utf-8"))[1:]:
        title, _, body = part.strip().partition("\n")
        if title and body.strip():
            sections.append({"section": len(sections) + 1, "title": title.strip(), "text": body.strip()})
    return sections


def retrieve(question):
    """Ранжирование абзацев справочника с повышенным весом заголовка."""
    query = terms(question)
    if re.search(r"следующ\w* (?:день|сутки)|завтра|второй день|через сутки", question.lower()):
        query.add("d1")
    ranked = []
    for entry in handbook():
        score = 4 * len(query & terms(entry["title"])) + len(query & terms(entry["text"]))
        if score:
            ranked.append({**entry, "score": score})
    return sorted(ranked, key=lambda p: -p["score"])[:2]


def draft(level):
    obs = inspect_level(level)
    return {"level": level, "title": f"Проверить прохождение уровня {level} в версии 1.1",
            "text": obs["text"] + " Проверить лимит ходов и события начала и завершения уровня. "
            "Для проверки гипотезы о сложности провести A/B-тест."}


def release_notes(version):
    """Единственное изменение в сценарии задано в генераторе, а не в метриках."""
    from gamepulse.generate import LEVEL_5_LOGIT, RELEASE
    if version == "1.0":
        text = ("Версия 1.0 — исходный вариант симуляции с десятью уровнями. "
                "Уровень 5 в ней имел базовую сложность. Данных о более ранних версиях нет.")
    elif version == "1.1":
        when = RELEASE.strftime("%d.%m.%Y")
        change = "повысили" if LEVEL_5_LOGIT["1.1"] < LEVEL_5_LOGIT["1.0"] else "изменили"
        text = (f"В обновлении 1.1 от {when} в симуляции {change} сложность уровня 5. "
                "Сложность остальных девяти уровней сохранилась. Других изменений в сценарии нет.")
    else:
        raise ValueError("Доступны только описания версий 1.0 и 1.1.")
    return {"version": version, "text": text}


def metric(key, n=None):
    labels = {
        "new_players": ("Новые игроки", "int"),
        "multi_session": ("Доля игроков с несколькими сессиями", "%"),
        "session_minutes": ("Средняя длина сессии", " мин"),
        "sessions_per_player": ("Сессий на игрока", ""),
        "minutes_per_player": ("Время в игре на игрока", " мин"),
        "first_win": ("Доля побед с первой попытки", "%"),
        "retry": ("Доля повторных попыток после первого поражения", "%"),
        "attempts": ("Среднее число попыток среди начавших", ""),
    }
    label, unit = labels[key]
    a, b, delta = pair(key, n or 1)

    def fmt(value):
        if unit == "%":
            return pct(value)
        if unit == "int":
            return str(int(value))
        return f"{value:.2f}".replace(".", ",") + unit

    prefix = f"Уровень {n}. " if n else ""
    return {"metric": key, "before": a, "after": b, "delta": delta,
            "text": f"{prefix}{label} в версии 1.0 — {fmt(a)}, в 1.1 — {fmt(b)}."}


@lru_cache(maxsize=1)
def return_counts():
    """Восстанавливаем совместные события по игрокам, не делим одну долю на другую."""
    from gamepulse.generate import comparison_cohorts, generate_players
    from gamepulse.data import validate_players
    players = comparison_cohorts(validate_players(generate_players()))
    totals = {}
    for v in ("1.0", "1.1"):
        cohort = players[players.game_version == v]
        source = metrics()[v, 1]
        if len(cohort) != source["new_players"] or any(
                abs(cohort[f"returned_d{d}"].mean() - source[f"retention_d{d}"]) > 0.000001
                for d in (1, 3, 7)):
            raise ValueError("Профили не совпадают со сводкой релиза. Разбивка по дням недоступна.")
        for previous, day in ((1, 3), (3, 7)):
            for active in (0, 1):
                group = cohort[cohort[f"returned_d{previous}"] == active]
                totals[v, day, active] = (int(group[f"returned_d{day}"].sum()), len(group))
    return totals


def return_segments(day):
    previous = {3: 1, 7: 3}[day]
    groups = return_counts()
    a, n = groups["1.0", day, 1]
    b, m = groups["1.1", day, 1]
    c, s = groups["1.0", day, 0]
    d, t = groups["1.1", day, 0]
    if not min(n, m, s, t):
        raise ValueError("Слишком мало наблюдений для сравнения групп.")
    text = (f"Среди тех, кто заходил на D{previous}, на D{day} вернулись "
            f"{a} из {n} ({pct(a/n)}) в версии 1.0 и {b} из {m} ({pct(b/m)}) в 1.1. "
            f"Среди пропустивших D{previous} — {pct(c/s)} и {pct(d/t)} соответственно.")
    return {"previous": previous, "counts": [a, n, b, m], "inactive_counts": [c, s, d, t],
            "active_delta": b/m-a/n, "inactive_delta": d/t-c/s, "text": text}
