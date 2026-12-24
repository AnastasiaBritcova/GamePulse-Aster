"""Реальные HTTP-запросы к Uvicorn и проверки входа до обращения к модели."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, patch

from starlette.requests import Request

from gamepulse import api, serving
from scripts.check_release import server
from scripts.smoke import EXAMPLE, OPENER, call, smoke


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        log = tempfile.TemporaryFile(mode="w+")
        cls.addClassCleanup(log.close)
        cls.url = cls.enterClassContext(server(3, log))
        cls.probe = smoke(cls.url, 3)

    def test_health_version_and_manifest(self):
        self.assertEqual(call(self.url, "/health"), {"status": "ok", "model_version": 3})
        self.assertEqual(call(self.url, "/version")["run_id"], self.probe["run_id"])

    def test_monitoring_keeps_demo_separate_from_live_traffic(self):
        first = call(self.url, "/monitoring")
        self.assertEqual(first["quality"]["source"], "synthetic_replay")
        self.assertEqual(first["model_version"], self.probe["model_version"])
        self.assertEqual(first["app_version"], "v2.0")
        self.assertEqual(first["training_ref"], "refs/tags/v2.0.0")
        self.assertTrue(first["traffic"]["requests"] > 0)
        call(self.url, "/predict", EXAMPLE)
        new = call(self.url, "/monitoring")
        self.assertEqual(new["traffic"]["requests"], first["traffic"]["requests"] + 1)
        self.assertEqual(new["quality"], first["quality"])
        self.assertNotIn("player_id", json.dumps(new))

    def test_probability_and_request_id(self):
        result = call(self.url, "/predict", EXAMPLE)
        self.assertAlmostEqual(result["p_d1"], 0.6912339444441269, places=6)
        self.assertNotEqual(result["request_id"], self.probe["request_id"])

    def test_form_and_schema(self):
        with OPENER.open(self.url + "/", timeout=5) as page:
            html = page.read()
        self.assertIn(b"/static/workshop.css", html)
        self.assertIn(b"/static/workshop.js", html)
        form = html.split(b'<form id="form"', 1)[1].split(b"</form>", 1)[0]
        self.assertNotIn(b"data-example", form)
        for name in EXAMPLE:
            self.assertIn(f'name="{name}"'.encode(), form)
        comparison = html.split(b'id="asterResults"', 1)[1].split(b"</dialog>", 1)[0]
        self.assertIn("Победа со второй попытки".encode(), comparison)
        self.assertIn(b"/static/aster.webp", html)
        self.assertIn(b"/static/light-game.css", html)
        self.assertIn(b"/static/light-game.js", html)
        self.assertIn(b'id="gameOpen"', html)
        self.assertIn(b"/static/monitoring.css", html)
        self.assertIn(b"/static/monitoring.js", html)
        assets = {
            "monitoring.js": ("text/javascript", "application/javascript"),
            "monitoring.css": ("text/css",),
            "workshop.css": ("text/css",),
            "workshop.js": ("text/javascript", "application/javascript"),
            "light-game.css": ("text/css",),
            "light-game.js": ("text/javascript", "application/javascript"),
            "workshop.webp": ("image/webp",),
            "aster.webp": ("image/webp",),
        }
        for name, types in assets.items():
            with self.subTest(asset=name), OPENER.open(f"{self.url}/static/{name}", timeout=5) as response:
                self.assertIn(response.headers.get_content_type(), types)
                content = response.read()
                self.assertTrue(content)
                if name.endswith(".webp"):
                    self.assertEqual(content[:4], b"RIFF")
                    self.assertEqual(content[8:12], b"WEBP")
                if name == "workshop.js":
                    self.assertIn(b"/predict", content)
        schema = call(self.url, "/openapi.json")["paths"]["/predict"]["post"]
        fields = schema["requestBody"]["content"]["application/json"]["schema"]
        self.assertEqual(set(fields["required"]), set(EXAMPLE))
        self.assertFalse(fields["additionalProperties"])

    def test_duplicate_hints_cannot_inflate_prediction(self):
        payload = {**EXAMPLE, "sessions_24h": 1, "play_seconds_24h": 120,
                   "first_session_seconds": 120, "inactive_seconds": 86280,
                   "levels_completed": 0, "losses": 0, "unfinished_attempts": 1,
                   "bought_moves": 0, "invited_by_friend": 0}
        call(self.url, "/predict", {**payload, "hints_used": 1}, 200)
        call(self.url, "/predict", {**payload, "hints_used": 40}, 422)

    def test_purchased_continuation_requires_an_attempt(self):
        row = {**EXAMPLE, "levels_completed": 0, "losses": 1, "unfinished_attempts": 0,
               "hints_used": 0, "bought_moves": 1}
        call(self.url, "/predict", row, 422)
        for field in ("levels_completed", "losses", "unfinished_attempts"):
            call(self.url, "/predict", {**row, field: row[field] + 1}, 200)

    def test_bad_values(self):
        for data in [None, {}, [], {"sessions_24h": True}, {"invited_by_friend": 2}, {"losses": 0},
                     {"sessions_24h": "3"}, {"levels_completed": 11}, {"inactive_seconds": 86400}, {"play_seconds_24h": 1},
                     {"player_id": "sensitive_test_string"}]:
            with self.subTest(data=data):
                body = (EXAMPLE | data) if data else (b"null" if data is None else data)
                response = call(self.url, "/predict", body, 422)
                self.assertNotIn("sensitive_test_string", json.dumps(response))

    def test_json_limits(self):
        for data in (b"", b"[]]", b'{"x":1,"x":2}', bytes([255])):
            call(self.url, "/predict", data, 400)
        call(self.url, "/predict", b"x" * 1025, 413)
        call(self.url, "/predict", EXAMPLE, 415, "text/plain")
        padded = json.dumps(EXAMPLE).encode().ljust(1024)
        call(self.url, "/predict", padded)

    def test_unknown_version_and_corrupt_snapshot(self):
        with self.assertRaises(ValueError):
            serving.load_model(99)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "v3").mkdir()
            (root / "v3/manifest.json").write_bytes((serving.SERVING / "v3/manifest.json").read_bytes())
            (root / "v3/model.skops").write_bytes(b"bad")
            with patch.object(serving, "SERVING", root), self.assertRaises(RuntimeError):
                serving.load_model(3)


def request(chunks):
    receive = AsyncMock(side_effect=[
        {"type": "http.request", "body": chunk, "more_body": i < len(chunks) - 1}
        for i, chunk in enumerate(chunks)])
    return Request({"type": "http", "method": "POST", "path": "/predict",
                    "headers": [(b"content-type", b"application/json")]}, receive)


class SafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_invalid_or_chunked_body_never_reaches_model(self):
        with patch.object(api, "predict_one") as predict, redirect_stdout(io.StringIO()):
            for chunks, status in [([b""], 400), ([b"{}"], 422), ([b"x" * 700, b"x" * 325], 413)]:
                response = await api.audit(request(chunks), api.predict)
                self.assertEqual(response.status_code, status)
            predict.assert_not_called()

    async def test_internal_error_does_not_leak_input_or_trace(self):
        log = io.StringIO()
        with patch.object(api, "predict_one", side_effect=RuntimeError("private_detail")), redirect_stdout(log):
            response = await api.audit(request([json.dumps(EXAMPLE).encode()]), api.predict)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(json.loads(log.getvalue())["status"], 500)
        for field in ("private_detail", "Traceback", *EXAMPLE):
            self.assertNotIn(field, response.body.decode() + log.getvalue())
