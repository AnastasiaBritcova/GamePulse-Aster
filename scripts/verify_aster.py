"""Сверка комплектности и агрегатов сохранённых прогонов без загрузки LLM."""
import json
from collections import Counter
from hashlib import sha256
from aster import ROOT, SHA256
from aster.evaluate import summarize


def verify(dataset, directory):
    file = ROOT / "eval" / dataset
    cases = [json.loads(line) for line in file.read_text().splitlines()]
    keys = {row["id"] for row in cases}
    report = json.loads((directory/"summary.json").read_text())
    logs = [json.loads(line) for line in (directory/"traces.jsonl").read_text().splitlines()]
    if (len(keys) != len(cases) or report["cases"] != len(keys) or report["repeats"] != 3
            or report["cases_sha256"] != sha256(file.read_bytes()).hexdigest()
            or report["llm_sha256"] != SHA256):
        raise ValueError(f"Не совпадают данные для {dataset}")
    runs = Counter((r["id"], r["mode"], r["seed"]) for r in logs)
    expected = Counter((k, mode, seed) for k in keys for mode in ("single", "agent") for seed in (41,42,43))
    if runs != expected:
        raise ValueError("Повтор или пропуск прогона")
    for row in logs:
        if (row["passed"] != (row["error"] is None)
                or row["tokens"] != sum(t["prompt"]+t["completion"] for t in row["traces"])
                or row["ms"] < 0 or row["traces"][-1]["status"] != row["status"]):
            raise ValueError(f"Повреждён трейс {row['id']}")
        for t in row["traces"]:
            for field in ("prompt", "completion"):
                if t[field] != sum(s.get(field,0) for s in t["steps"]):
                    raise ValueError(f"Не сходятся токены {row['id']}")
    for mode in ("single","agent"):
        actual = summarize([r for r in logs if r["mode"] == mode])
        if report[mode] != actual:
            raise ValueError(f"Не совпала сводка {dataset} {mode}")
        print(directory.relative_to(ROOT), mode, actual["passed"], "/", actual["runs"])


if __name__ == "__main__":
    folder = ROOT/"reports/aster"
    for dataset, sub in (("aster.jsonl", ""), ("aster_extra.jsonl", "extra"),
                         ("aster_check.jsonl", "check"), ("aster_release.jsonl", "release")):
        verify(dataset, folder/sub)
        archive = "archive/" if sub != "release" else ""
        verify(archive+dataset, folder/sub/"initial")
        if archive:
            verify(archive+dataset, folder/sub/"before_release")
