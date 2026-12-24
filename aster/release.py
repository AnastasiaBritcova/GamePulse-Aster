"""Разбор периода и ограничений для вопросов о релизах. Никаких данных игрока."""
import re
from dataclasses import dataclass


# Сначала извлекаем период, не принимая версию 1.1 и номер уровня за день.
_DAYS = re.compile(
    r"\b(?:(?:ret(?:ention)?|рет(?:еншн|еншен)?|удержани[ея])\s*)?"
    r"(?:[dд]|day|день|дня)\s*[-:]?\s*(\d+)\b(?!\.\d)"
    r"|\b(?:ret(?:ention)?|рет(?:еншн|еншен)?|удержани[ея])\s*[-:]?\s*(\d+)\b(?!\.\d)"
    r"|(?<![\w.])(\d+)(?:[- ]?(?:й|ый|ий|ого|ой|ом|е|ые|го))?\s*"
    r"(?:день|дня|дней|дне|сутки|суток|days?|d)\b")
_WORDS = ("перв", "втор", "трет", "четверт", "пят", "шест", "седьм", "восьм", "девят", "десят")
RETENTION = re.compile(r"\bret(?:ention)?\b|ретенш|ретенс|удержан|возврат|возвращ|вернул")
PRODUCT = re.compile(r"обновлен|обновил|версии?|верси[яюей]|релиз|патч|апдейт|чейнджлог|changelog|release notes|\b1\.[01]\b")
CONTENTS = re.compile(
    r"вошл|включ|добав|изменил[иа]\b|поменял[иа]\b|исправил|вн[её]сл|выпустил|"
    r"состав|патч[- ]?ноут|changelog|release notes|список измен|какие (?:были )?изменения в|нового|нововвед|"
    r"что (?:было|за|в |а )|что с (?:новым|последним) релиз|когда|дата|описание|в чем разница|чем отлича|расскаж")
AFTER = re.compile(r"после\b|результат|эффект|повлия|изменени[ея] (?:метрик|показател)|динамик|сравни|сопостав|цифр")
DIAGNOSE = re.compile(r"почему|найди|провал|просад|просел|сильнее|худш|проблем|узк|разбер|падени|причин|слабое место|сильней|потерял")
ADVISE = re.compile(r"исправить|повыс|поднять|улучш|рост[ау]?\b|увелич|рекоменд|посовет|что (?:нам )?(?:с)?делать|как вернуть")
DEFINITION = re.compile(r"что (?:это|такое|значит|именно означает|означает)|в какой момент считается|как (?:считать|счита|измер|рассчит)|определени|формул")
LEVELS = re.compile(r"уров|этап|прохожд|конверси|сложн|воронк")
PLAYER = re.compile(r"прогноз|вероятност|профил|шанс|(?:мой|этот|этого|данный) игрок|вернется ли (?:он|игрок)|игрок вернется|вернусь")
SHORT = re.compile(r"только (?:цифр|по|удерж|дол|[dд]|ret)|без (?:детал|подроб|разбор|анализ|уров)")
METRICS = {
    "new_players": r"новых игрок|новые игрок|размер когорт|сколько (?:было )?игроков (?:в |пришло)",
    "multi_session": r"повторн\w* сесси|больше одной сессии|несколько сессий",
    "session_minutes": r"(?:длин|длит|продолжительност|средн)\w*(?: \w+)? сесси|сколько длит\w* сесси",
    "sessions_per_player": r"сесси\w* на игрока|сколько сессий|(?:число|количество) сессий",
    "minutes_per_player": r"минут\w* на игрока|время в игре|времени в игре|сколько (?:в среднем )?играют",
    "first_win": r"с перв\w* попытк",
    "retry": r"повтор\w* (?:после|попыт)|втор\w* попытк\w* после",
    "attempts": r"сколько попыток|число попыток|средн\w* (?:число )?попыт",
}


def periods(text):
    days = {int(next(v for v in m.groups() if v)) for m in _DAYS.finditer(text)}
    for i, stem in enumerate(_WORDS, 1):
        if re.search(rf"\b{stem}\w* (?:день|дня|дне|сутки)\b", text):
            days.add(i)
    if re.search(r"через (?:одну )?неделю|спустя неделю|недельн\w* удержан|через семь дней", text):
        days.add(7)
    if re.search(r"через три дня|спустя три дня", text):
        days.add(3)
    if re.search(r"через сутки|следующ\w* день", text):
        days.add(1)
    return sorted(days)


@dataclass(frozen=True)
class Intent:
    action: str
    metric: str | None = None
    reason: str = ""


def intent(text, days, level, previous_day):
    """Явные ограничения имеют приоритет над предположением планировщика."""
    product = PRODUCT.search(text)
    ret = bool(RETENTION.search(text) or days)
    levels = LEVELS.search(text)
    advice = ADVISE.search(text)
    if re.search(r"задач|тикет|запиши|сохрани", text):
        return None
    if re.search(r"платеж|заплат|монетиз|dau\b|mau\b|crash|баги|рейтинг|скачивани|установок|расходы|бюджет", text):
        return Intent("unsupported", reason="Для этого показателя в данных релиза нет значений.")
    if DEFINITION.search(text) and ret and not days:
        return Intent("definition")
    if days and DEFINITION.search(text):
        if len(days) == 1 and days[0] != 1:
            return Intent("definition")
        return None
    if DEFINITION.search(text) and not product:
        return None
    if PLAYER.search(text) and not product:
        if any(d != 1 for d in days):
            return Intent("unsupported", reason="Для отдельного игрока есть только прогноз D1. D3 и D7 доступны для групп игроков.")
        return None
    if product and not ret and not re.search(r"после\b|метрик|конверси|сесси|охват|процент", text) and (CONTENTS.search(text) or
            (re.search(r"что изменилось|что поменялось|какие изменен", text) and not AFTER.search(text))):
        return Intent("notes")
    if not ret and not re.search(r"если|сравни побед|два исход|проигр|побед.*пораж", text):
        for key, pattern in METRICS.items():
            if re.search(pattern, text):
                return Intent("metric", key)
    if level is not None and levels and not ret:
        return None
    if level is not None and days:
        return Intent("clarify", reason="В сводке удержание доступно по версии в целом. Показать возврат всей группы или прохождение этого уровня?")
    if ret and not days and re.search(r"\b(?:месяц\w*|недел\w*|дн\w*|сут\w*|день|day|два|двадцать)\b", text):
        return Intent("clarify", reason="За какой период показать возврат игроков? Доступны D1, D3 и D7.")
    if len(days) > 1:
        return Intent("trend")
    if days:
        return Intent("release")
    if ret and (DIAGNOSE.search(text) or re.search(r"реже|упал", text)) and levels:
        return Intent("scan")
    if ret and re.search(r"реже возвращ|упал возврат|просел возврат", text):
        return Intent("scan")
    if ret or (product and AFTER.search(text) and not levels):
        if advice:
            if previous_day:
                return Intent("release")
            return Intent("clarify", reason="Какую метрику хочешь улучшить — D1, D3 или D7?")
        return Intent("trend")
    if advice and not levels:
        if previous_day:
            return Intent("release")
        return Intent("clarify", reason="Что хочешь улучшить — удержание D1, D3, D7 или прохождение уровня?")
    if levels and level is None and DIAGNOSE.search(text):
        return Intent("scan")
    if product and not levels:
        return Intent("overview")
    return None


FOLLOW_UP = re.compile(
    r"^(?:а |и |ну |давай )?(?:почему|зачем|что (?:дальше|еще|делать|провер|исправ|предл|это значит)|"
    r"как (?:это|провер|бы ты|улучш|подня|исправ|ты думаешь|тебе|можно|нам |лучше|еще)|если без|без |объясни|поясни|расскажи подро|"
    r"попроще|проще|подробнее|короче|друг\w* (?:иде|вариант|гипотез)|предложи|дай |придумай|"
    r"еще|а если|если |давай|есть ли |иначе|можно |звучит|не (?:нрав|хоч)|какие (?:еще|идеи)|что думаешь)")
IDEA = re.compile(r"гипотез|иде[юияй]|эксперимент|предлож|придум|совету|[aа]/[bб]|вариант|рекоменд")
GAME = re.compile(r"игр|головолом|звезд|кристалл|ходов|подсказ|мастерск|награ|геймпле|прохожд|удержан")
ACTION = re.compile(r"задач|тикет|сохран|запиш|оформ|созда[нлт]|отправ|опублик|подтверд")
PROFILE = re.compile(r"приглаш|покуп|купил|побед|поражен|проигр|пройде|прогноз|профил|сменить")


def request_kind(question, previous, level):
    """Продолжение использует последнее наблюдение, конкретные новые запросы идут в инструменты."""
    q = question.lower().replace("ё", "е").strip()
    if ACTION.search(q) or PROFILE.search(q) or level is not None:
        return None
    if PRODUCT.search(q) or any(re.search(p, q) for p in METRICS.values()):
        return None
    if re.search(r"baseline|бейслайн|brier|roc|auc|как (?:играть|работает)|что такое|метрик|конверси|уровн|термин", q):
        return None
    if previous and FOLLOW_UP.search(q) and not re.search(r"погод|рецепт|борщ|футбол|столиц", q):
        return "followup"
    if GAME.search(q) and (IDEA.search(q) or ADVISE.search(q) or re.search(r"что думаешь|как тебе|что бы ты|как бы ты", q)):
        return "idea"
    return None
