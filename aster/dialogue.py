"""Свободный ответ по данным инструментов. У автора текста нет доступа к действиям."""
import re
import secrets
from functools import lru_cache
from time import perf_counter

from . import WRITER, WRITER_SHA256, release
from .agent import ask
from .download import valid
from .tools import release_notes
from .store import Exchange

SYSTEM = """Ты Астер, игровой аналитик. На русском, на ты, как коллеге. Ответь прямо на последний вопрос в двух коротких предложениях, до 45 слов. Без заголовков и приветствий.
«Мастерская света» — головоломка. Игрок зажигает звёзды и идёт к кристаллу за ограниченное число ходов. Есть подсказки и дополнительные ходы за игровые монеты.
Опирайся только на данные инструментов. D1, D3 и D7 — дни возврата в игру. Никогда не называй дни уровнями. Новые механики предлагай как идеи. Возможные причины называй гипотезами. Не выдумывай статистику, результаты экспериментов или выполненные действия. Точные цифры уже показаны. Не оценивай размер будущего эффекта."""
MAX_INPUT = 1350
MAX_OUTPUT = 122
FACTUAL = {"notes", "release", "scan", "metric", "level", "trend", "simulate", "predict", "definition", "search"}
NUM = re.compile(r"(?<!\d)[−+\-]?\d+(?:[.,]\d+)?\s*%")
UNSAFE = re.compile(r"<\||\|>|https?://|[\u3400-\u9fff]|(?:задач\w*|тикет) (?:успешно )?(?:создан|сохран|отправлен)|"
                    r"(?:создал|сохранил|отправил|записал) (?:новую |твою )?(?:задач|тикет)|"
                    r"гарантированно|точно (?:повысит|поднимет)|доказано, что", re.I)


@lru_cache(maxsize=1)
def writer():
    if not valid(WRITER, WRITER_SHA256):
        raise RuntimeError("Проверьте веса модели ответа")
    from llama_cpp import Llama
    return Llama(model_path=str(WRITER), n_ctx=2048, n_gpu_layers=0,
                 n_threads=4, n_threads_batch=4, verbose=False)


def generate(question, facts, task, previous):
    llm = writer()
    history = ""
    if previous:
        history = (f"<|im_start|>user\n{previous.question}<|im_end|>\n"
                   f"<|im_start|>assistant\n{previous.answer}<|im_end|>\n")
    prompt = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n{history}"
              f"<|im_start|>user\nДанные инструментов: {facts}\nЗадача: {task}\n"
              f"Вопрос коллеги: {question}<|im_end|>\n<|im_start|>assistant\n")
    ids = llm.tokenize(prompt.encode(), add_bos=False, special=True)
    if len(ids) > MAX_INPUT:
        if previous:
            return generate(question, facts, task, None)
        raise ValueError("Слишком длинный запрос")
    out = llm(ids, max_tokens=MAX_OUTPUT, temperature=.51, top_p=.88, top_k=32,
              seed=secrets.randbits(31), stop=["<|im_end|>", "<|im_start|>"])
    choice = out["choices"][0]
    return (choice["text"], out["usage"]["prompt_tokens"],
            out["usage"]["completion_tokens"], choice["finish_reason"])


def clean(text, reason, evidence):
    text = text.replace("**", "").strip()
    if reason == "length":
        ends = list(re.finditer(r"[.!?](?=\s|$)", text))
        if not ends:
            return ""
        text = text[:ends[-1].end()]
    if not re.search("[а-яА-Я]", text) or UNSAFE.search(text):
        return ""

    def rates(s):
        return {m.replace(".", ",").replace(" ", "").replace("−", "-") for m in NUM.findall(s)}

    def invented(line):
        if rates(line) - rates(evidence):
            return True
        return bool(re.search(r"\d+\s*п\.?\s*п\.?", line) and
                    re.search(r"ожида|прогноз|долж|выраст|повыс|увеличится", line, re.I))

    sentences = re.split(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z])|\n+", text)
    filtered = " ".join(line.strip() for line in sentences if not invented(line)).strip()
    return filtered if re.search("[а-яА-Я]", filtered) else ""


def instructions(question, result):
    status = result["status"]
    if status == "notes":
        return "Перескажи только содержание или дату запрошенного обновления своими словами."
    if status in ("definition", "search"):
        return "Объясни простыми словами по справке. Сохрани смысл определения."
    if status in ("simulate", "predict"):
        return "Это прогноз возврата в игру через 24–48 часов. Объясни именно шанс вернуться, без выводов о победе и причинности."
    if status == "followup":
        return ("Учти предыдущую реплику. Если просят другой вариант, смени саму идею, "
                "строго учти исключения коллеги. Предложи, что именно поменять в игре.")
    if status == "idea" or release.IDEA.search(question) or release.ADVISE.search(question):
        return ("Предложи одно конкретное изменение в игре. Объясни, зачем игроку вернуться. "
                "Как его проверить в A/B-тесте? Без прогноза эффекта.")
    if "почему" in question or "worst" in result.get("facts", {}) or "segment" in result.get("facts", {}):
        return ("Сформулируй гипотезу о поведении игроков и предложи проверку через эксперимент. "
                "По одному сравнению версий нельзя доказать причину.")
    return "Объясни результат своими словами. Учитывай направление изменения."


def respond(planner, model, context, question, profile):
    start = perf_counter()
    previous = context.exchange
    result = ask(planner, model, context, question, profile, conversational=True)
    status, trace = result["status"], result["trace"]
    q = question.lower().replace("ё", "е").strip()
    if status not in FACTUAL | {"idea", "followup"}:
        context.exchange = None
        return result
    evidence = result["answer"]
    if status == "followup":
        evidence = previous.evidence
    elif status == "idea":
        previous = None
        evidence = "Обсуждаем идею для игры. Данных о её эффекте пока нет."
    else:
        previous = None
    if status in ("scan", "release") and result.get("facts", {}).get("worst"):
        evidence += "\n" + release_notes("1.1")["text"]
        trace["steps"].append({"tool": "release_notes", "version": "1.1"})
    if release.SHORT.search(q) and status in FACTUAL:
        context.exchange = Exchange(question, result["answer"], evidence)
        return result
    step = {"tool": "compose", "model": "Qwen3-4B-Instruct-2507", "prompt": 0, "completion": 0}
    trace["steps"].append(step)
    try:
        summary = evidence
        if status in ("release", "followup") and "Среди тех, кто заходил" in evidence:
            summary = re.sub(r"\bD(\d+)\b", r"на \1-й день", evidence)
            summary = "Возврат игроков по дням после установки. " + summary
        elif status in ("predict", "simulate"):
            summary = "Целевая метрика — повторный вход игрока на следующий день. " + evidence
        text, inp, out, reason = generate(question, summary, instructions(q, result), previous)
        step.update(prompt=inp, completion=out)
        trace["prompt"] += inp
        trace["completion"] += out
        answer = clean(text, reason, evidence)
        if status in ("predict", "simulate") and not re.search(r"верн|возвра|повторн\w* вход|зайд", answer, re.I):
            answer = ""
        step["outcome"] = "generated" if answer else "filtered"
    except (ImportError, OSError, RuntimeError, ValueError):
        step["outcome"] = "unavailable"
        answer = ""
    if answer:
        result.update(answer=answer, evidence=evidence, generated=True)
        context.exchange = Exchange(question, answer, evidence)
    else:
        result.update(answer=evidence, generated=False)
        context.exchange = Exchange(question, evidence, evidence)
    trace["ms"] = round((perf_counter()-start)*1000, 2)
    return result
