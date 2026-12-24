"""Загрузка локальных моделей с проверкой контрольных сумм до замены файлов."""
import argparse
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from . import REVISION, SHA256, WEIGHTS, WORK, WRITER, WRITER_REVISION, WRITER_SHA256

URL = f"https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/{REVISION}/Qwen3-0.6B-Q8_0.gguf"
WRITER_URL = ("https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/"
              f"{WRITER_REVISION}/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")


def valid(path, digest=SHA256):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest() == digest


def ensure(path, url, digest):
    if not valid(path, digest):
        WORK.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=WORK, delete=False) as f:
            tmp = Path(f.name)
            try:
                with urlopen(url, timeout=90) as src:
                    copyfileobj(src, f)
                f.close()
                if not valid(tmp, digest):
                    raise ValueError("Неверная контрольная сумма GGUF")
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    print(f"SHA-256 OK · {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner-only", action="store_true", help="Только выбор инструментов для оценки")
    args = parser.parse_args()
    ensure(WEIGHTS, URL, SHA256)
    if not args.planner_only:
        ensure(WRITER, WRITER_URL, WRITER_SHA256)


if __name__ == "__main__":
    main()
