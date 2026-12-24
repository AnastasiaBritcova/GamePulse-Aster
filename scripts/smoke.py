"""Проверка запущенного сервиса по HTTP. Использует только стандартную библиотеку."""

import argparse
import json
import math
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = {
    "sessions_24h": 3,
    "play_seconds_24h": 1500,
    "first_session_seconds": 480,
    "inactive_seconds": 28800,
    "levels_completed": 6,
    "losses": 4,
    "unfinished_attempts": 1,
    "hints_used": 2,
    "invited_by_friend": 1,
    "bought_moves": 1
}
OPENER = build_opener(ProxyHandler({}))


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def call(url, path, data=None, expected=200, content_type="application/json"):
    payload = data if isinstance(data, bytes) or data is None else json.dumps(data).encode()
    req = Request(url.rstrip("/") + path, data=payload, headers={"Content-Type": content_type})
    try:
        resp = OPENER.open(req, timeout=5)
    except HTTPError as exc:
        resp = exc
    with resp:
        check(resp.status == expected, f"{path} — HTTP {resp.status}, ожидался {expected}")
        body = json.load(resp)
        if path == "/predict":
            check(body.get("request_id") and body["request_id"] == resp.headers.get("X-Request-ID"),
                  "Неверный идентификатор запроса")
            if expected != 200:
                check("error" in body and "p_d1" not in body, "Некорректный ответ об ошибке")
        return body


def smoke(url, version, timeout=45):
    deadline = time.monotonic() + timeout
    while True:
        try:
            health = call(url, "/health")
            break
        except (URLError, OSError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.25)
    check(health["status"] == "ok" and health["model_version"] == version, "Сервис не готов")
    meta = call(url, "/version")
    path = ROOT / "serving" / f"v{version}" / "manifest.json"
    snapshot = json.loads(path.read_text())
    check(meta == {**snapshot, "app_version": "v2.0"}, "Версия не совпадает с манифестом или приложением")
    result = call(url, "/predict", EXAMPLE)
    check(result["model_version"] == version, "Модель не соответствует версии API")
    check(math.isclose(result["p_d1"], 0.6912339444441269, abs_tol=1e-6),
          "Контрольный прогноз case02 изменился")
    return {**meta, "health": health["status"], "case": "case02", **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8041")
    parser.add_argument("--version", type=int, choices=[2, 3], default=3)
    args = parser.parse_args()
    print(json.dumps(smoke(args.url, args.version), indent=2))
