#!/usr/bin/env bash
# Один образ, три последовательных запуска — выпуск, откат и возврат.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v docker >/dev/null; then
    echo "Для проверки контейнера нужен Docker." >&2
    exit 1
fi
docker info >/dev/null
image=gamepulse-ai:v2.0
build_args=(--tag "$image")
revision=""
# Не приписываем коммиту содержимое сборки из незакоммиченных файлов.
if command -v git >/dev/null && [[ "$(git rev-parse --show-toplevel 2>/dev/null)" == "$PWD" ]] &&
    changes="$(git status --porcelain --untracked-files=normal)" && [[ -z "$changes" ]]; then
    revision="$(git rev-parse --verify HEAD)"
    build_args+=(--tag "gamepulse-ai:sha-$revision" --label "org.opencontainers.image.revision=$revision")
fi
mkdir -p artifacts/docker
run_dir="$(mktemp -d artifacts/docker/run.XXXXXX)"
docker build "${build_args[@]}" .
image_id="$(docker image inspect --format '{{.Id}}' "$image")"
[[ "$image_id" =~ ^sha256:[0-9a-f]{64}$ ]]
printf '%s\n' "$image_id" | tee "$run_dir/image-id.txt"
container_id=""
cleanup() {
    if [[ -n "$container_id" ]]; then
        docker logs "$container_id" >"$log_prefix.jsonl" 2>"$log_prefix.stderr.log" || true
        docker rm --force "$container_id" >/dev/null
        container_id=""
    fi
}
trap cleanup EXIT

check_version() {
    local version="$1" address
    log_prefix="$run_dir/$2-v$version"
    container_id="$(docker run --detach --cpus=1 --memory=1g \
        --publish 127.0.0.1::8000 --env "GAMEPULSE_MODEL_VERSION=$version" "$image_id")"
    address="$(docker port "$container_id" 8000/tcp)"
    [[ "$address" =~ ^127\.0\.0\.1:[0-9]+$ ]]
    python -m scripts.smoke --url "http://$address" --version "$version" | tee "$log_prefix.smoke.log"
    python -m scripts.check_web --url "http://$address" --version "$version" | tee "$log_prefix.web.json"
    cleanup
}

check_version 3 01
check_version 2 02
check_version 3 03
python - "$run_dir" "$image" "$revision" <<'PY'
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
phases = [json.loads(p.read_text()) for p in sorted(folder.glob("*.web.json"))]
versions = [phase["model_version"] for phase in phases]
if versions != [3, 2, 3]:
    raise SystemExit("Некорректный порядок версий контейнера")
summary = {
    "image": sys.argv[2], "image_id": (folder / "image-id.txt").read_text().strip(),
    "git_sha": sys.argv[3] or None, "versions": versions, "phases": phases,
}
(folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
PY
echo "Выпуск, откат и возврат проверены. Логи в $run_dir"
