#!/bin/zsh
# Двойной щелчок в Finder запускает демо из готовой папки проекта.
set -eu
cd "${0:A:h}"
python_bin="$PWD/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
    echo 'Сначала установите Python 3.12 и зависимости по разделу «Быстрый запуск» в README.md.'
    exit 1
fi
if ! "$python_bin" -c 'import fastapi, uvicorn, skops.io, llama_cpp' >/dev/null 2>&1; then
    echo 'Зависимости сервиса ещё не установлены. Выполните .venv/bin/python -m pip install -r requirements-aster.txt'
    exit 1
fi
"$python_bin" -m aster.download
# При запущенной прошлой версии не прерываем открытый диалог.
port=""
for candidate in 8042 8043 8044; do
    url="http://127.0.0.1:$candidate"
    if curl -fsS --max-time 3 "$url/openapi.json" 2>/dev/null |
       "$python_bin" -c 'import json, sys; v=json.load(sys.stdin)["info"]; sys.exit(not (v["title"]=="GamePulse AI · Астер" and v["version"]=="2.2.1"))' 2>/dev/null; then
        echo "Астер уже запущен. Откройте $url/"
        exit 0
    fi
    if [[ -z "$port" ]] && ! curl -sS --max-time 2 "$url/health" >/dev/null 2>&1; then
        port=$candidate
    fi
done
if [[ -z "$port" ]]; then
    echo 'Порты 8042–8044 заняты. Остановите предыдущую копию приложения.'
    exit 1
fi
echo "Когда появится Uvicorn running, откройте http://127.0.0.1:$port/"
echo 'Для остановки нажмите Control + C.'
export GAMEPULSE_MODEL_VERSION=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec "$python_bin" -m uvicorn aster.web:app --host 127.0.0.1 --port "$port" --no-access-log
