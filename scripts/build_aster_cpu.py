"""Сборка llama-cpp-python для Mac без Metal, например в терминальной сессии без GPU."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen

SOURCE = ("https://files.pythonhosted.org/packages/d7/0f/b26ceec20294f5d592ac137ccc2f10e91fa1f35bb8555906b5718a625ac1/"
          "llama_cpp_python-0.3.19.tar.gz")
SHA = "6816e4a0a74ae9a356e7a0546e13147543f01f695c86a28d940e4b86519acf13"


def main():
    if sys.platform != "darwin" or sys.prefix == sys.base_prefix:
        raise SystemExit("Запускайте в виртуальном окружении на macOS.")
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "llama.tar.gz"
        with urlopen(SOURCE, timeout=90) as src:
            content = src.read()
        if hashlib.sha256(content).hexdigest() != SHA:
            raise RuntimeError("Не совпала контрольная сумма исходного пакета.")
        archive.write_bytes(content)
        with tarfile.open(archive) as package:
            package.extractall(folder, filter="data")
        source = Path(folder) / "llama_cpp_python-0.3.19"
        config = source / "CMakeLists.txt"
        text = config.read_text()
        if text.count('set(GGML_METAL "ON"') != 1:
            raise RuntimeError("Не удалось определить настройку Metal.")
        config.write_text(text.replace('set(GGML_METAL "ON"', 'set(GGML_METAL "OFF"'))
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps",
                        "--force-reinstall", str(source)], check=True,
                       env=dict(os.environ, CMAKE_BUILD_PARALLEL_LEVEL="6"))


if __name__ == "__main__":
    main()
