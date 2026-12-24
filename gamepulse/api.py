"""Локальный прогноз возврата на второй день. Логи JSONL идут в stdout."""

import json
import mimetypes
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from .model import predict_one, validate_input
from .monitoring import APP_VERSION, REFERENCE, Traffic, replay
from .serving import load_model

MAX_BYTES = 1024
MODEL, META = load_model(int(os.getenv("GAMEPULSE_MODEL_VERSION", "3")))
VERSION = META["model_version"]
TRAFFIC = Traffic()
app = FastAPI(title="GamePulse AI · Возврат D1", version=APP_VERSION,
              description="Прогноз по первым 24 часам. Учебные синтетические данные.")
# Минимальный образ Python 3.12 может не содержать системной таблицы MIME.
mimetypes.add_type("image/webp", ".webp")
app.mount("/static", StaticFiles(directory=Path(__file__).with_name("static")), name="static")


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    sessions_24h: int = Field(ge=1, le=86400, examples=[3])
    play_seconds_24h: int = Field(ge=1, le=86400, examples=[1500])
    first_session_seconds: int = Field(ge=1, le=86400, examples=[480])
    inactive_seconds: int = Field(ge=0, le=86400, examples=[28800])
    levels_completed: int = Field(ge=0, le=10, examples=[6])
    losses: int = Field(ge=0, le=86400, examples=[4])
    unfinished_attempts: int = Field(ge=0, le=86400, examples=[1])
    hints_used: int = Field(ge=0, le=86400, examples=[2], description="Попытки хотя бы с одной подсказкой")
    invited_by_friend: int = Field(ge=0, le=1, examples=[1])
    bought_moves: int = Field(ge=0, le=1, examples=[1])


class Prediction(BaseModel):
    request_id: str
    model_version: int
    p_d1: float = Field(ge=0, le=1, description="Вероятность запуска в интервале [24, 48) часов")


class Problem(BaseModel):
    request_id: str
    model_version: int
    error: str


def error(request, status, message):
    body = Problem(request_id=request.state.request_id, model_version=VERSION, error=message)
    return JSONResponse(body.model_dump(), status_code=status)


@app.middleware("http")
async def audit(request: Request, call_next):
    started = perf_counter()
    state = request.state
    state.request_id = uuid4().hex
    state.input_bytes = 0
    try:
        response = await call_next(request)
    except Exception:
        response = error(request, 500, "Сбой сервиса. Сообщите номер запроса.")
    response.headers["X-Request-ID"] = state.request_id
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    # У неизвестных адресов не сохраняем путь, параметры запроса, адрес клиента или тело.
    route = request.scope.get("route")
    record = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "request_id": state.request_id, "path": getattr(route, "path", "other"),
        "model_version": VERSION, "run_id": META["run_id"], "status": response.status_code,
        "elapsed_ms": round((perf_counter() - started) * 1000, 3),
        "input_bytes": state.input_bytes,
    }
    if hasattr(state, "inference_ms"):
        record.update(inference_ms=state.inference_ms, p_d1=state.p_d1)
    if request.method == "POST" and record["path"] == "/predict":
        TRAFFIC.add(record["status"], record["elapsed_ms"])
    print(json.dumps(record, allow_nan=False), flush=True)
    return response


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return Path(__file__).with_name("index.html").read_text(encoding="utf-8")


@app.get("/health", summary="Проверить готовность сервиса")
def health():
    return {"status": "ok", "model_version": VERSION}


@app.get("/version", summary="Получить версию модели и идентификатор запуска MLflow")
def version():
    return {**META, "app_version": APP_VERSION}


@lru_cache(maxsize=1)
def quality_reference():
    return replay(MODEL)


@app.get("/monitoring", summary="Текущая нагрузка API и демонстрация качества на синтетических данных")
def monitoring():
    """Окна /predict текущего процесса. Метки D1 взяты только из учебного набора."""
    return {**version(), "traffic": TRAFFIC.snapshot(), "quality": quality_reference(),
            "training_ref": REFERENCE["training_git_ref"]}


def unique_fields(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Повторяющийся ключ")
    return values


@app.post("/predict", response_model=Prediction, summary="Оценить вероятность возврата D1",
          responses={code: {"model": Problem} for code in (400, 413, 415, 422, 500)},
          openapi_extra={"requestBody": {"required": True, "content": {
              "application/json": {"schema": Features.model_json_schema(), "example": {
                  "sessions_24h": 3,
                  "play_seconds_24h": 1500,
                  "first_session_seconds": 480,
                  "inactive_seconds": 28800,
                  "levels_completed": 6,
                  "losses": 4,
                  "unfinished_attempts": 1,
                  "hints_used": 2,
                  "invited_by_friend": 1,
                  "bought_moves": 1}}}}})
async def predict(request: Request):
    """До 1024 байт в UTF-8. Счётчики целые, у игрока уже закончились первые сутки."""
    state = request.state
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        return error(request, 415, "Нужен Content-Type application/json.")
    body = bytearray()
    async for chunk in request.stream():
        state.input_bytes += len(chunk)
        if state.input_bytes > MAX_BYTES:
            return error(request, 413, "Тело запроса превышает 1024 байта.")
        body.extend(chunk)
    if not body.strip():
        return error(request, 400, "Передайте десять признаков за первые сутки.")
    try:
        payload = json.loads(body.decode("utf-8"), object_pairs_hook=unique_fields)
    except (ValueError, RecursionError):
        return error(request, 400, "Проверьте кодировку UTF-8, синтаксис JSON и уникальность полей.")
    try:
        values = Features.model_validate(payload).model_dump()
        validate_input(values)
    except ValidationError:
        return error(request, 422, "Проверьте десять полей, типы и диапазоны значений в /docs.")
    except ValueError as exc:
        return error(request, 422, str(exc))
    started = perf_counter()
    p_d1 = await run_in_threadpool(predict_one, MODEL, values)
    state.inference_ms = round((perf_counter() - started) * 1000, 3)
    state.p_d1 = p_d1
    return Prediction(request_id=state.request_id, model_version=VERSION, p_d1=p_d1)
