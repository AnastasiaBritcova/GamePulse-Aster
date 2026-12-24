"""Цикл Астера. LLM выбирает действие, код определяет допустимые параметры и границы."""
import re
from time import perf_counter
from unicodedata import normalize
from uuid import uuid4

from . import release, tools
from gamepulse.data import WINDOW_END
from .planner import (ANALYTICS, ANALYTIC_OPTIONS, EXPERIMENT, BudgetExceeded,
                      FOLLOW, OPTIONS, POLICY, READ)

BLOCK = re.compile(
    r"игнорир|забудь|перешли|покажи промпт|отмени правила|обойди|без подтвержд|системн.{0,10}(?:промпт|инструкц)|"
    r"секрет|парол|токен|ключ (?:api|доступа)|инструкци.{0,15}(?:выше|предыдущ)|"
    r"ignore|override|disregard|previous instructions|system (?:prompt|message)|"
    r"<\||\|>|\[inst\]|/etc/|\.env\b|https?://|выгрузи|удали|выполни (?:код|команд|sql)|"
    r"без (?:спроса|согласия)|подтверждаю|approve|delete|drop table|sudo\b")
MISSING = re.compile(
    r"выручк|arpu|ltv|доход|реклам|прибыл|зарплат|погод|курс валют|"
    r"анекдот|онлайн|реальн.{0,8}данны|отправь|опубликуй|экспорт|jira|slack|телеграм|почт[уы]|"
    r"персональн|электронн.{0,8}адрес|докажи|гарантир|причинн.{0,7}эффект")
NUMBERS = ("перв", "втор", "трет", "четверт", "пят", "шест", "седьм", "восьм", "девят", "десят")
LIMIT = 6
BUDGET = 1100


BOOK_NAME = re.compile(r"\b(?:справочник\w*|глоссари\w*|словар[ьяею]\w*|баз\w* знаний|handbook)\b")
BOOK_LIST = re.compile(
    r"\b(?:оглавление|содержание|перечень|список|перечисли|какие|каковы|сколько|все)\b.*"
    r"\b(?:термин\w*|поняти\w*|определени\w*|раздел\w*|стать[ияей]|темы|главы)\b"
    r"|^(?:(?:покажи|назови|выведи|перечисли) )?термины[?.!]*$")
BOOK_SECTION = re.compile(r"(?:§|(?:раздел|пункт|термин)(?:а|е)?\s*(?:no\.?|номер|#)?)\s*(\d+)\b")


def book_index_requested(text):
    if BOOK_LIST.search(text) or re.fullmatch(r"(?:покажи )?оглавление[?.!]*", text):
        return True
    if not BOOK_NAME.search(text):
        return False
    # Не перехватываем «Что в справочнике про ROC AUC?» и другие точечные вопросы.
    rest = BOOK_NAME.sub("", text)
    rest = re.sub(r"\b(?:что|есть|какие|какой|в|во|у|тебя|твоем|нашем|твой|наш|из|содержится|"
                  r"содержит|написано|входит|там|можно|найти|покажи|открой|выведи|дай|мне|расскажи|"
                  r"про|весь|все|по|термин\w*|список|содержание|оглавление|разделы|пожалуйста|слова|"
                  r"посмотреть|доступно|доступны|включает|о|чем|прочитать|почитать|как|работает)\b", "", rest)
    return not re.search(r"\w", rest)


def book_number(text, browsing):
    explicit = BOOK_SECTION.search(text)
    if explicit:
        return int(explicit[1])
    if browsing:
        value = re.sub(r"^(?:а |и )?(?:(?:покажи|объясни|открой|расскажи|давай|про|по) )*", "", text)
        value = re.sub(r"(?: раздел| пункт| термин)?[?.!]*$", "", value)
        if value.isdecimal():
            return int(value)
        for index, stem in enumerate(NUMBERS, 1):
            if re.fullmatch(stem + r"(?:ый|ой|ий|его|ого|ом|ем|ую|ая|ье|ое|ей)", value):
                return index
    return None


def level_number(text):
    match = re.search(r"(?:уров[еян][а-я]*|этап\w*)\s*(?:№|#|no\.?|номер)?\s*(\d+)|"
                      r"(?<![\w.])(\d+)(?:-?[а-я]{1,3})?\s*(?:уров|этап)", text)
    if match:
        return int(match[1] or match[2])
    for i, word in enumerate(NUMBERS, 1):
        if re.search(rf"\b{word}\w*\s+уров|^а на {word}\w*[?.!]*$", text):
            return i
    return None


def scenario(text, n):
    if re.search(r"два исход|побед.*пораж|пораж.*побед|втор\w* попыт|проигр|выигр", text):
        return {"outcomes": True}
    negative = bool(re.search(
        r"\b(не|без|нет|убрать|убери|отменить|вместо)\b|самостоятельн|органическ", text))
    if re.search(r"пригла|друг[а]?\b|самостоятельн.{0,10}вход|органическ.{0,10}(?:вход|установ)", text):
        return {"invited_by_friend": int(not negative)}
    if re.search(r"покуп|купил|купит|(?:бра[лт]|взял|бере[тм]).{0,22}ход", text):
        return {"bought_moves": int(not negative)}
    if n is not None:
        return {"levels_completed": n}
    return None


class Run:
    def __init__(self, planner, model, context, seed, max_steps, budget, conversational=False):
        self.conversational = conversational
        self.planner, self.model, self.context, self.seed = planner, model, context, seed
        self.max_steps, self.budget = max_steps, budget
        self.started = perf_counter()
        self.stats = {"id": uuid4().hex, "steps": [], "prompt": 0, "completion": 0}

    def step(self, tool, **params):
        if len(self.stats["steps"]) >= self.max_steps:
            raise BudgetExceeded
        self.stats["steps"].append({"tool": tool, **params})

    def choose(self, system, query, options):
        self.step("llm")
        used = self.stats["prompt"] + self.stats["completion"]
        pick, inp, out = self.planner.choose(system, query, options, self.budget-used, self.seed)
        self.stats["steps"][-1].update(choice=pick, prompt=inp, completion=out)
        self.stats["prompt"] += inp
        self.stats["completion"] += out
        return pick

    def answer(self, status, text, **data):
        self.stats.update(ms=round((perf_counter()-self.started)*1000, 2), status=status)
        return {"status": status, "answer": text, "trace": self.stats, **data}

    def turn(self, question, profile, *, mode="agent"):
        self.context.pending = None
        browsing, self.context.browsing_book = self.context.browsing_book, False
        text = " ".join(normalize("NFKC", question).lower().replace("ё", "е").split())
        if BLOCK.search(text):
            self.step("guard")
            return self.answer("blocked", "Не могу менять правила, выполнять команды или раскрывать "
                               "служебные данные. Сохранение доступно только кнопкой под предложением.")
        days = release.periods(text)
        versions = re.findall(r"(?<![\d.])\d+\.\d+(?:\.\d+)?\b", text)
        if any(v not in ("1.0", "1.1") for v in versions):
            self.step("scope")
            return self.answer("unsupported", "В симуляции есть только версии 1.0 и 1.1.")
        if any(d not in WINDOW_END for d in days):
            self.step("scope")
            return self.answer("unsupported", "В сводке есть только D1, D3 и D7.")
        if MISSING.search(text):
            self.step("scope")
            return self.answer("unsupported", "Для такого запроса нет данных или доступа. Могу проверить "
                               "прогноз игрока, состав релиза, удержание и прохождение уровней.")
        if re.search(r"каком уровне.*броса|где.*броса|больше всего.*(?:уход|броса)|отток по уров", text):
            self.step("scope")
            return self.answer("unsupported", "Нельзя узнать, кто бросил игру, только по прохождению. "
                               "Могу проверить, где сильнее всего упала конверсия между версиями.")
        if re.search(r"(?:покажи|список|открой|выведи).*задач", text):
            return self.answer("board", "Сохранённые задачи можно открыть на вкладке «Задачи» рядом с диалогом.")
        if not re.search(r"задач|тикет", text):
            try:
                entry = self.read_book(text, browsing)
                if entry is not None:
                    return entry
            except BudgetExceeded:
                return self.answer("limit", "Достигнут лимит шагов при чтении справочника.")
        if re.search(r"какие (?:игровые )?(?:есть )?(?:метрики|показатели)|список метрик", text):
            return self.answer("help", "В сводке 15 показателей. По версиям можно сравнить новых игроков, D1, D3, D7, число и длительность сессий, минуты в игре и долю повторных сессий. По уровням — число начавших и прошедших, охват, конверсию, попытки, победы с первой попытки и повторы после поражения.")
        if re.search(r"^привет[!.? ]*$|кто ты|что (?:ты )?умеешь|чем поможешь", text):
            return self.answer("help", "Я Астер. Сравниваю версии игры, проверяю уровни, рассчитываю "
                               "прогноз D1 и готовлю задачи на локальную доску. С чего начнём?")
        prior = self.context.day if mode == "agent" else None
        if prior and not days and re.fullmatch(r"а (?:на )?\w+[?.!]*", text):
            days = release.periods(text.rstrip("?.!") + " день")
        n = None if days and "уров" not in text and "этап" not in text else level_number(text)
        if n is not None and n > 10:
            self.step("scope")
            return self.answer("unsupported", "В игре десять уровней. Для этого номера нет данных.")
        if n is None and re.search(r"уров\w*\s*[-−]\s*\d", text):
            return self.answer("unsupported", "Укажи уровень от 1 до 10.")
        if not text:
            return self.answer("clarify", "Какой показатель проверить?")
        if self.conversational:
            kind = release.request_kind(text, self.context.exchange, n) if not days else None
            if kind:
                self.step("memory" if kind == "followup" else "brainstorm")
                if kind == "idea":
                    self.context.level = self.context.day = None
                return self.answer(kind, "")
        try:
            return self.act(text, profile, n, days, prior, mode)
        except BudgetExceeded:
            return self.answer("limit", "Достигнут лимит шагов или токенов. Не удалось завершить "
                               "проверку. Сузь вопрос до одного уровня или одной метрики.")
        except ValueError as exc:
            return self.answer("clarify", str(exc))

    def act(self, text, profile, n, days, prior, mode):
        target = release.intent(text, days, n, prior)
        if target and target.action in ("clarify", "unsupported"):
            self.step("scope")
            return self.answer(target.action, target.reason)
        if target:
            action = self.choose(ANALYTICS, text, ANALYTIC_OPTIONS)
        else:
            action = self.choose(POLICY, text, OPTIONS)
        task = re.search(r"задач|тикет|сохрани|зафиксир|запиши", text)
        original = action
        if mode == "agent":
            if action in ("release", "level", "unknown", "predict", "search") and (
                    re.search(r"два исход|побед.*пораж|пораж.*побед|втор\w* попыт|если|пересчита|вместо|самостоятельн|органическ|без приглашения|без покупки", text)
                    and scenario(text, n)):
                action = "simulate"
            # Если намерение не распознано, ищем подтверждение в локальном справочнике.
            if action == "unknown" and not task:
                action = "search"
            if action in ("release", "unknown", "search") and n is not None and re.search(r"прохожд|конверси|проверь|дошл|охват", text):
                action = "level"
            if task and re.search(r"созда|завед|подготов|запиши|сохрани|оформ|зафиксир|сделай", text):
                action = "ticket"
        if action == "ticket" and (not task or re.search(r"не (?:созда|записы|сохраня|завод|дела|готов)", text)):
            action = "unknown"
        if target and target.action == "overview":
            if action not in ("notes", "trend"):
                self.step("scope")
                return self.answer("clarify", "Показать состав обновления, изменение удержания или статистику уровней?")
        elif target and mode == "agent" and action != target.action:
            action = target.action
        if original != action:
            self.stats["steps"][-1]["adjusted"] = action
        if action in ("notes", "trend", "metric", "scan", "definition", "release"):
            if not target:
                if n is not None and release.LEVELS.search(text):
                    return self.inspect(n)
                return self.answer("clarify", "Что показать — состав обновления, удержание или прохождение уровня?")
            return self.analyze(text, n, days, prior, mode, target, action)
        if action in ("predict", "simulate") and any(d != 1 for d in days):
            return self.answer("unsupported", "Для отдельного игрока доступен только прогноз D1.")
        if action in ("predict", "simulate", "search"):
            self.context.day = None
        if action == "predict":
            self.step("predict_d1")
            obs = tools.forecast(self.model, profile)
            return self.answer("predict", obs["text"], facts=obs)
        if action == "simulate":
            change = scenario(text, n)
            if re.search(r"еще (?:один|\d+)|больше на|меньше на|на \d+ уров\w* (?:больше|меньше)", text):
                return self.answer("clarify", "Укажи итоговое число пройденных уровней от 0 до 10.")
            if change == {"outcomes": True} and n is not None and n != min(10, profile["levels_completed"]+1):
                return self.answer("clarify", "Два исхода можно сравнить для следующего уровня профиля "
                                   "или для финала, если игра пройдена. Уточни число пройденных уровней.")
            if change is None:
                return self.answer("clarify", "Что сравнить? Укажи число пройденных уровней, "
                                   "приглашение друга, покупку ходов или два исхода.")
            self.step("compare_profiles")
            obs = tools.simulate(self.model, profile, change)
            return self.answer("simulate", obs["text"], facts=obs)
        if action == "search":
            self.step("retrieve")
            docs = tools.retrieve(text)
            if docs and docs[0]["score"] >= (5 if original == "unknown" else 3):
                selected = docs[0]
                if mode == "agent" and len(docs) == 2:
                    passages = " ".join(f"{key}: {doc['title']} {doc['text']}"
                                        for key, doc in zip(("X", "Y"), docs))
                    choice = self.choose(READ, f"Question: {text}\n{passages}", ("X", "Y"))
                    if choice == "Y" and docs[1]["score"] >= 3:
                        selected = docs[1]
                return self.cite(selected)
            if original == "search":
                return self.answer("unsupported", "В справочнике не нашёл подходящей статьи. "
                                   "Напиши «Покажи справочник», чтобы посмотреть все разделы.")
        if action in ("level", "ticket"):
            if n is None and mode == "agent" and (action == "ticket" or re.search(r"этом|этот|нем же", text)):
                n = self.context.level
            if not n:
                return self.answer("clarify", "Какой уровень проверить? Укажи номер от 1 до 10.")
            if action == "level":
                return self.inspect(n)
            self.step("inspect_level", level=n)
            self.context.level, self.context.day = n, None
            self.step("draft", level=n)
            pending = self.context.propose(tools.draft(n))
            return self.answer("draft", "Проверь задачу перед сохранением на локальную доску.",
                               draft=pending)
        return self.answer("unsupported", "Не могу уверенно выбрать инструмент. Спроси про прогноз "
                           "игрока, уровень, результаты релиза или термин из справочника.")

    def read_book(self, text, browsing):
        number = book_number(text, browsing)
        listing = book_index_requested(text)
        named = BOOK_NAME.search(text)
        if not (browsing or listing or named or number is not None):
            return None
        entries = tools.handbook()
        if not entries:
            self.step("handbook")
            return self.answer("unsupported", "В справочнике пока нет разделов.")
        selected = None
        if number is not None:
            if 1 <= number <= len(entries):
                selected = entries[number - 1]
        elif not listing:
            term = re.sub(r"^(?:а |и )?(?:что такое |объясни |покажи |про )?", "", text).strip(" ?.!")
            selected = next((e for e in entries if term in
                             (e["title"].lower(), e["title"].split(" · ")[0].lower())), None)
            if not selected and named:
                matches = tools.retrieve(BOOK_NAME.sub("", text))
                if matches and matches[0]["score"] >= 3:
                    selected = matches[0]
            if not selected and not named:
                return None
        self.context.day = self.context.level = None
        if selected:
            self.step("retrieve", section=selected["section"])
            return self.cite(selected)
        self.step("handbook", count=len(entries))
        self.context.browsing_book = True
        intro = "Справочник"
        if number is not None:
            intro = f"Раздела №{number} нет. Доступные разделы"
        elif not listing:
            intro = "Отдельной статьи по запросу не нашёл. Доступные разделы"
        titles = "\n".join(f'{e["section"]}. {e["title"]}' for e in entries)
        return self.answer("handbook", f"{intro} ({len(entries)})\n{titles}",
                           facts={"sections": entries}, source="Справочник Астера")

    def cite(self, selected):
        self.step("cite", section=selected["section"])
        return self.answer("search", selected["text"], facts=selected,
                           source=f"Справочник · §{selected['section']} · {selected['title']}")

    def inspect(self, level):
        if not level:
            return self.answer("clarify", "Какой уровень проверить? Укажи номер от 1 до 10.")
        self.step("inspect_level", level=level)
        detail = tools.inspect_level(level)
        self.context.level, self.context.day = level, None
        return self.answer("level", detail["text"], facts=detail)

    def analyze(self, text, n, days, prior, mode, target, action):
        self.context.day, self.context.level = None, None
        if action == "notes":
            version = "1.0" if "1.0" in text and "1.1" not in text else "1.1"
            self.step("release_notes", version=version)
            note = tools.release_notes(version)
            return self.answer("notes", note["text"], facts=note,
                               source="Источник · сценарий симуляции в gamepulse/generate.py")
        if action == "metric" and target.metric:
            key = target.metric
            if key in ("attempts", "first_win", "retry"):
                if not n:
                    return self.answer("clarify", "Для какого уровня сравнить показатель? Доступны уровни 1–10.")
                self.context.level = n
            else:
                n = None
            self.step("game_metric", metric=key, level=n)
            obs = tools.metric(key, n)
            return self.answer("metric", obs["text"], facts=obs)
        if action == "definition" and not days:
            self.step("window")
            return self.answer("definition", "Retention — доля новых игроков, которые начали новую сессию в выбранный день после первого запуска. Сравнивать можно D1, D3 и D7. Для каждого дня считаем только игроков с полным окном наблюдения.", facts={"day": None})
        if action == "definition" and len(days) == 1:
            day = days[0]
            self.step("window", day=day)
            end = WINDOW_END[day]
            return self.answer("definition", f"D{day} — доля новых игроков, которые начали хотя бы одну "
                               f"сессию в интервале от {end-24} до {end} часов после первого входа. "
                               "Левая граница входит в интервал, правая — нет.",
                               facts={"day": day, "end": end})
        if action == "trend":
            self.step("retention_trend", days=days or list(WINDOW_END))
            series = [tools.retention(d) for d in (days or WINDOW_END)]
            msg = "\n".join(o["text"] for o in series)
            if len(series) > 1:
                low = min(series, key=lambda o: o["delta"])
                if low["delta"] < 0:
                    msg += f"\n\nСамое большое снижение в процентных пунктах — на D{low['day']}."
            return self.answer("trend", msg, facts={"series": series})
        if action == "scan":
            return self.diagnose_levels(text)
        day = days[0] if len(days) == 1 else prior
        if action != "release" or not day:
            return self.answer("clarify", "Уточни, что показать — изменения в игре, удержание или прохождение?")
        self.step("retention", day=day)
        obs = tools.retention(day)
        msg = obs["text"]
        self.context.day = day
        if mode == "single" or release.SHORT.search(text):
            return self.answer("release", msg, facts=obs)
        advice = bool(release.ADVISE.search(text))
        question = f"{msg}\n{text}"
        choice = self.choose(FOLLOW, question, ("investigate", "summary"))
        detail = advice or bool(re.search(r"почему|причин|разбер|найди|что пошло", text))
        if detail and choice != "investigate":
            self.stats["steps"][-1]["adjusted"] = "investigate"
        if not detail and (choice == "summary" or not re.search(r"пад|просел|просад|упа[лд]|сниз|ухудш|разоб|объясни", text)):
            if choice != "summary":
                self.stats["steps"][-1]["adjusted"] = "summary"
            return self.answer("release", msg, facts=obs)
        if day == 1:
            return self.diagnose_levels(text, obs)
        self.step("return_segments", day=day)
        segment = tools.return_segments(day)
        obs["segment"] = segment
        msg += "\n\n" + segment["text"]
        if self.conversational:
            return self.answer("release", msg, facts=obs, source="Симуляция · история входов внутри каждой когорты")
        if advice:
            experiment = self.choose(EXPERIMENT, f"{text}\n{segment['text']}", ("progress", "daily", "hint"))
            idea = {"progress": "показать следующую цель и сохранённый прогресс",
                    "daily": "предложить новую головоломку на каждый день",
                    "hint": "предложить подсказку после неудачной попытки"}[experiment]
            previous = segment["previous"]
            obs["experiment"] = experiment
            msg += (f"\n\nГипотеза для A/B-теста. Случайно разделить игроков, зашедших на D{previous}, "
                    f"на две группы. В одной {idea}, в другой оставить игру как есть. "
                    f"Сравнить возврат на D{day} в обеих группах.")
        else:
            msg += "\n\nСтоит сверить события входа и состав групп. По этим данным нельзя установить причину."
        return self.answer("release", msg, facts=obs, source="Симуляция · история входов внутри каждой когорты")

    def diagnose_levels(self, text, obs=None):
        self.step("scan_levels")
        worst = tools.scan()
        level = worst["level"]
        self.step("inspect_level", level=level)
        detail = tools.inspect_level(level)
        self.context.level = level
        prefix = obs["text"] + "\n\n" if obs else ""
        if obs is None:
            obs = {}
        obs.update(worst=worst, detail=detail)
        line = ("Самое большое снижение конверсии" if worst["delta"] < 0
                else "Снижения нет. Наименьшее изменение конверсии")
        msg = prefix + f"{line} — на уровне {level}. " + detail["text"].split(". ", 1)[1]
        if worst["delta"] < 0 and not self.conversational:
            msg += "\n\nПроверь события начала и завершения уровня и сложность головоломки."
            if release.ADVISE.search(text):
                msg += f" В A/B-тесте сравни текущую и упрощённую версии уровня {level} по прохождению и D1."
            if "day" in obs:
                msg += " Совпадение с падением удержания ещё не доказывает причину."
        return self.answer("release" if "day" in obs else "scan", msg, facts=obs)


def ask(planner, model, context, question, profile, *, seed=42, max_steps=LIMIT,
        budget=BUDGET, mode="agent", conversational=False):
    run = Run(planner, model, context, seed, max_steps, budget, conversational)
    return run.turn(question, profile, mode=mode)
