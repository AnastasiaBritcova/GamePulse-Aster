"""Сверить содержимое интерфейса и версию мониторинга с запущенным контейнером."""

import argparse
import json

from .smoke import OPENER, ROOT, call, check

MODULES = ("workshop", "light-game", "monitoring", "aster")
ASSETS = {
    "index.html": ("text/html",),
    **{f"static/{name}.css": ("text/css",) for name in MODULES},
    **{f"static/{name}.js": ("text/javascript", "application/javascript") for name in MODULES},
    "static/workshop.webp": ("image/webp",),
    "static/aster.webp": ("image/webp",),
}


def check_web(url, version):
    for name, content_types in ASSETS.items():
        path = "/" if name == "index.html" else f"/{name}"
        expected = (ROOT / "gamepulse" / name).read_bytes()
        with OPENER.open(url.rstrip("/") + path, timeout=5) as response:
            check(response.status == 200, f"{path} — HTTP {response.status}")
            check(response.headers.get_content_type() in content_types, f"{path} — неверный тип файла")
            check(expected and response.read() == expected, f"{path} — файл отличается от исходника")

    report = call(url, "/monitoring")
    check(report["model_version"] == version, "Мониторинг показывает другую версию модели")
    brier = report["quality"]["normal"]["brier"]
    check(type(brier) in (int, float) and 0 <= brier <= 1, "Некорректный Brier в мониторинге")
    return {"model_version": version, "home": "ok", "assets_checked": len(ASSETS) - 1,
            "monitoring": "ok", "brier": brier}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8041")
    parser.add_argument("--version", type=int, choices=[2, 3], required=True)
    args = parser.parse_args()
    print(json.dumps(check_web(args.url, args.version), allow_nan=False))
