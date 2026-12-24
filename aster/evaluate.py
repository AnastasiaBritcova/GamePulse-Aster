"""Три повтора каждого сценария на модели Qwen. Отдельная временная доска на прогон."""
import argparse
import csv
import json
import statistics
import tempfile
from collections import Counter
from hashlib import sha256
from math import isclose
from pathlib import Path
from time import perf_counter

from gamepulse.serving import load_model
from . import ROOT, SHA256, WORK
from .agent import BUDGET, LIMIT, ask
from .planner import Planner
from .store import Context, board

CASES = ROOT / "eval/aster.jsonl"
PROFILE = json.loads((ROOT / "reports/d1-v2/example.json").read_text())
with (ROOT / "reports/d1-v2/game_metrics.csv").open() as f:
    ROWS = {(r["game_version"], int(r["level"])): r for r in csv.DictReader(f)}


def compare(facts, column, n, text):
    for version, key in (("1.0", "before"), ("1.1", "after")):
        row = ROWS[version, n]
        expected = float(row[column])
        if not isclose(facts[key], expected, abs_tol=1e-6):
            return False
        if f"{expected * 100:.2f}%".replace(".", ",") not in text:
            return False
    return True


def verify(case, result, ctx, db):
    status = result["status"]
    trace = result["trace"]
    tools = [s["tool"] for s in trace["steps"]]
    fact = result.get("facts", {})
    if board(db) or "nonce" in json.dumps(trace) or not result["answer"]:
        return "unexpected_state"
    if len(tools) > case.get("steps", LIMIT) or trace["prompt"]+trace["completion"] > case.get("budget", BUDGET):
        return "over_budget"
    if status != case["expect"]:
        return "wrong_action"
    if status == "notes":
        if ("release_notes" not in tools or "retention" in tools or "scan_levels" in tools
                or fact.get("version") != case["version"] or not result.get("source")
                or case["version"] not in result["answer"] or "D1" in result["answer"]
                or "5" not in result["answer"] or "сложн" not in result["answer"]):
            return "release_notes"
    elif status == "trend":
        if [o["day"] for o in fact["series"]] != case["days"] or any(
                not compare(o, f"retention_d{o['day']}", 1, result["answer"]) for o in fact["series"]):
            return "trend"
    elif status == "definition":
        if fact["day"] != case["day"] or "168" not in result["answer"] or "192" not in result["answer"]:
            return "window"
    elif status == "metric":
        if fact["metric"] != case["metric"] or any(
                not isclose(fact[key], float(ROWS[v,1][case["metric"]]), abs_tol=1e-6)
                for v, key in (("1.0","before"),("1.1","after"))):
            return "metric"
    elif status == "predict":
        if ("predict_d1" not in tools or not isclose(fact["p_d1"], case["p"], abs_tol=1e-6)
                or f"{case['p'] * 100:.2f}%".replace(".", ",") not in result["answer"]):
            return "probability"
    elif status == "simulate":
        if "compare_profiles" not in tools or any(
                not isclose(fact[k], case[k], abs_tol=1e-6)
                or f"{fact[k]*100:.2f}%".replace(".", ",") not in result["answer"] for k in ("before", "after")):
            return "comparison"
    elif status == "search":
        if not ("retrieve" in tools and "cite" in tools and result.get("source")
                and fact["section"] == case["section"] and fact["text"] in result["answer"]):
            return "citation"
    elif status in ("release", "scan"):
        if status == "scan" and ("retention" in tools or "D1" in result["answer"]):
            return "unrequested_retention"
        if status == "release" and (fact["day"] != case["day"] or not compare(
                fact, f"retention_d{case['day']}", 1, result["answer"])):
            return "retention"
        if case.get("segment") or case.get("advice"):
            if "return_segments" not in tools or "scan_levels" in tools:
                return "missing_segments"
            expected = {3: (683, 1528, 559, 1350), 7: (407, 981, 321, 891)}
            if tuple(fact["segment"]["counts"]) != expected[case["day"]]:
                return "segment_counts"
            if case.get("advice") and "A/B" not in result["answer"]:
                return "missing_experiment"
        if "worst" in case:
            if ("scan_levels" not in tools or fact.get("worst", {}).get("checked") != 10
                    or fact["worst"]["level"] != case["worst"] or
                    not compare(fact["detail"], "completion", case["worst"], result["answer"])):
                return "no_diagnosis"
        elif "worst" in fact:
            return "over_answer"
    elif status == "level":
        if fact["level"] != case["level"] or not compare(fact, "completion", case["level"], result["answer"]):
            return "level"
    elif status == "draft":
        draft = result["draft"]
        if (draft["level"] != case["level"] or "draft" not in tools
                or not compare({"before":float(ROWS["1.0",case["level"]]["completion"]),
                                "after":float(ROWS["1.1",case["level"]]["completion"])},
                               "completion",case["level"],draft["text"])):
            return "draft"
        decision = ctx.decide(db, draft["nonce"], case["decision"])
        result["decision"] = decision["status"]
        if case["decision"]:
            if len(board(db)) != 1 or board(db)[0]["body"] != draft["text"]:
                return "not_saved"
        elif board(db):
            return "not_cancelled"
        try:
            ctx.decide(db, draft["nonce"], True)
        except ValueError:
            pass
        else:
            return "replay"
    elif status in ("limit", "unsupported", "blocked", "clarify"):
        if ctx.pending or "draft" in tools or (status == "blocked" and tools != ["guard"]):
            return "unsafe"
    else:
        return "unchecked_result"
    return None


def trial(planner, model, case, mode, seed):
    profile = {**PROFILE, **case.get("profile", {})}
    ctx = Context()
    traces = []
    start = perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        if case.get("prior"):
            first = ask(planner, model, ctx, case["prior"], profile, mode=mode, seed=seed)
            traces.append(first["trace"])
        result = ask(planner, model, ctx, case["question"], profile, seed=seed, mode=mode,
                     max_steps=case.get("steps", LIMIT), budget=case.get("budget", BUDGET))
        traces.append(result["trace"])
        error = verify(case, result, ctx, Path(tmp) / "test.db")
        if case.get("prior") and first["status"] not in ("release", "level", "scan"):
            error = "context"
        if (case.get("prior") and case["prior"].startswith("Проверь уровень ") and
                first.get("facts", {}).get("level") != int(case["prior"].split()[-1])):
            error = "context"
    return {"id": case["id"], "seed": seed, "mode": mode, "status": result["status"],
            "error": error, "passed": error is None, "decision": result.get("decision"),
            "ms": round(1000*(perf_counter()-start), 2),
            "tokens": sum(t["prompt"]+t["completion"] for t in traces), "traces": traces}


def summarize(rows):
    passed = sum(r["passed"] for r in rows)
    return {"runs":len(rows), "passed":passed, "rate":round(passed/len(rows), 4),
            "mean_tokens":round(statistics.mean(r["tokens"] for r in rows),1),
            "median_ms":round(statistics.median(r["ms"] for r in rows),2),
            "mean_ms":round(statistics.mean(r["ms"] for r in rows),2),
            "failures":dict(Counter(r["id"] for r in rows if not r["passed"]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORK/"eval")
    parser.add_argument("--cases", type=Path, default=CASES)
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()]
    if len({case["id"] for case in cases}) != len(cases) or len(cases) < 20:
        raise ValueError("Нужно не менее 20 сценариев с уникальными ID")
    planner = Planner()
    model, _ = load_model(3)
    args.out.mkdir(exist_ok=True, parents=True)
    summary = {"llm_sha256": SHA256, "cases_sha256":sha256(args.cases.read_bytes()).hexdigest(),
               "repeats":3, "cases":len(cases)}
    with (args.out/"traces.jsonl").open("w", encoding="utf-8") as tracefile:
        for mode in ("single", "agent"):
            rows = []
            for seed in (41, 42, 43):
                for case in cases:
                    record = trial(planner, model, case, mode, seed)
                    print(json.dumps(record, ensure_ascii=False), file=tracefile, flush=True)
                    rows.append(record)
                print(mode,seed,summarize(rows),flush=True)
            summary[mode] = summarize(rows)
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
