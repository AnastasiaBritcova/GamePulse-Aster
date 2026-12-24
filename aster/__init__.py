"""Астер. Локальный агент для разбора игровых метрик и прогноза D1."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts" / "aster"
WEIGHTS = WORK / "qwen3-0.6b.gguf"
SHA256 = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
REVISION = "23749fefcc72300e3a2ad315e1317431b06b590a"

# Отдельные веса для свободного ответа. В выборе инструментов используется Qwen3-0.6B.
WRITER = WORK / "qwen3-4b-instruct-2507.gguf"
WRITER_REVISION = "a06e946bb6b655725eafa393f4a9745d460374c9"
WRITER_SHA256 = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
