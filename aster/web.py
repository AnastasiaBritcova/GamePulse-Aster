"""Тот же FastAPI и загруженная модель D1. Состояние диалога ограничено одним процессом."""
import json
import secrets
from threading import Lock
from time import monotonic

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from gamepulse.api import Features, MODEL, VERSION, app, unique_fields
from gamepulse.data import validate_input
from . import WORK
from .dialogue import respond
from .planner import Planner
from .store import Context, board

app.title = "GamePulse AI · Астер"
app.version = "2.2.1"
app.description = "Локальный агент и прогноз D1. Для POST /aster/* передайте X-Aster со значением 1."
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
DB = WORK / "issues.db"
LOG = WORK / "traces.jsonl"
TTL = 1800
SESSIONS = {}
LOCK = Lock()
planner = None


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    session: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{32}$")
    question: str = Field(min_length=1, max_length=360)
    profile: Features


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    session: str = Field(pattern=r"^[A-Za-z0-9_-]{32}$")
    nonce: str = Field(pattern=r"^[A-Za-z0-9_-]{32}$")
    approved: bool


def trace(record):
    WORK.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as file:
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=file)


def execute(data):
    global planner
    with LOCK:
        now = monotonic()
        for key in list(SESSIONS):
            if now - SESSIONS[key].touched >= TTL:
                del SESSIONS[key]
        sid = data.session
        if sid is not None and sid not in SESSIONS:
            raise HTTPException(409, "Диалог устарел. Начни новый разбор.")
        if isinstance(data, Decision):
            ctx = SESSIONS[sid]
            try:
                result = ctx.decide(DB, data.nonce, data.approved)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            trace({"event": "decision", "status": result["status"], "issue": result.get("id")})
            return result
        profile = data.profile.model_dump()
        try:
            validate_input(profile)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if planner is None:
            try:
                planner = Planner()
            except (ImportError, ValueError, RuntimeError, OSError) as exc:
                raise HTTPException(503, "Локальная модель недоступна. Проверь установку и веса Qwen.") from exc
        if sid is None:
            if len(SESSIONS) >= 128:
                del SESSIONS[min(SESSIONS, key=lambda k: SESSIONS[k].touched)]
            sid = secrets.token_urlsafe(24)
            SESSIONS[sid] = Context()
        ctx = SESSIONS[sid]
        ctx.touched = now
        result = respond(planner, MODEL, ctx, data.question, profile)
        trace(result["trace"])
        return {**result, "session": sid, "model_version": VERSION}


async def read(request, schema):
    if (request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json"
            or request.headers.get("x-aster") != "1"):
        raise HTTPException(415, "Нужны JSON и заголовок X-Aster.")
    body = bytearray()
    async for part in request.stream():
        request.state.input_bytes += len(part)
        if request.state.input_bytes > 4096:
            raise HTTPException(413, "Запрос превышает 4 КБ.")
        body.extend(part)
    try:
        return schema.model_validate(json.loads(body.decode(), object_pairs_hook=unique_fields))
    except (ValidationError, ValueError, RecursionError):
        raise HTTPException(422, "Проверь поля запроса и их типы.") from None


@app.get("/aster/board", summary="Посмотреть локальные задачи")
def issues():
    with LOCK:
        return {"issues": board(DB)}


def body_spec(schema):
    body = schema.model_json_schema()
    if "$defs" in body:
        body["properties"]["profile"] = body.pop("$defs")["Features"]
    return {"parameters": [{"in": "header", "name": "X-Aster", "required": True,
                            "schema": {"type": "string", "default": "1"}}],
            "requestBody": {"required": True, "content": {"application/json": {"schema": body}}}}


@app.post("/aster/chat", summary="Задать вопрос о прогнозе или релизе", openapi_extra=body_spec(Message))
async def chat(request: Request):
    return await run_in_threadpool(execute, await read(request, Message))


@app.post("/aster/decision", summary="Подтвердить или отменить предложенную запись",
          openapi_extra=body_spec(Decision))
async def decision(request: Request):
    return await run_in_threadpool(execute, await read(request, Decision))
