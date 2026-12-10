"""Run the eval suite.

    uv run python -m evals.run                       # auto: Gemini if a key is set, else fake
    uv run python -m evals.run --mode fake           # offline, deterministic (what CI runs)
    uv run python -m evals.run --mode gemini --judge gemini
    uv run python -m evals.run --only cmp-01 --verbose

Prints a summary + per-case table, writes a JSON report (evals/reports/), and exits 1 if
any threshold in thresholds.yaml is violated (so it can gate CI).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from agent import grounding
from agent.llm import make_llm
from agent.service import Assistant
from agent.tools import Toolbox
from evals import metrics
from evals.judge import make_judge

HERE = Path(__file__).parent


def run_case(bot: Assistant, case: dict) -> dict:
    thread = f"eval-{case['id']}-{time.time_ns()}"
    if case.get("setup_cart"):
        bot.set_cart(thread, case["setup_cart"])
    for msg in case.get("setup_turns", []):
        r = bot.chat(thread, msg)
        if r["pending_confirmation"]:
            bot.confirm(thread, True)

    t0 = time.perf_counter()
    res = bot.chat(thread, case["input"])
    if res["pending_confirmation"]:
        # The simulated human answers. Latency covers both graph runs, not "human time".
        res = bot.confirm(thread, case.get("confirm", "approve") == "approve")
    latency = (time.perf_counter() - t0) * 1000

    report = grounding.check(res["response"], res["evidence"],
                             [*res["derived_prices"], *grounding.prices_in(case["input"])])
    return {
        "id": case["id"],
        "difficulty": case.get("difficulty", "easy"),
        "input": case["input"],
        "expected_intent": case["expected_intent"],
        "intent": res["intent"],
        "expected_tools": case["expected_tools"],
        "trace": res["trace"],
        "tool_calls": res["tool_calls"],
        "response": res["response"],
        "evidence": res["evidence"],
        "grounded": report.ok,
        "grounding_issues": report.unknown_ids + report.unknown_prices,
        "composed": bool(res["grounding"]),  # True if an LLM-written answer went through validate
        "grounding_attempts": res["grounding_attempts"],
        "stripped": bool(res["grounding"].get("stripped")),
        "latency_ms": round(latency, 1),
    }


def check_thresholds(summary: dict, thresholds: dict) -> list[str]:
    failures = []
    for name, rule in thresholds.items():
        value = summary.get(name)
        if value is None:
            failures.append(f"{name}: no value (metric not computed)")
        elif "min" in rule and value < rule["min"]:
            failures.append(f"{name}: {value} < min {rule['min']}")
        elif "max" in rule and value > rule["max"]:
            failures.append(f"{name}: {value} > max {rule['max']}")
    return failures


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float) and v <= 1.0:
        return f"{v:.1%}"
    return f"{v}"


def print_report(rows: list[dict], summary: dict, by: dict, gates: dict, failures: list[str],
                 verbose: bool) -> None:
    print("\nPer case")
    print(f"{'id':8} {'diff':5} {'intent':14} {'traj':5} {'grnd':5} {'judge':6} {'ms':>8}  note")
    for r in rows:
        ok_i = r["intent"] == r["expected_intent"]
        note = "" if ok_i else f"routed to {r['intent']}"
        if r["trace"] != r["expected_tools"]:
            note += f"{'; ' if note else ''}trace={r['trace']}"
        if r.get("judge") and r["judge"]["score"] < 4:
            note += f"{'; ' if note else ''}judge: {r['judge']['rationale']}"
        print(f"{r['id']:8} {r['difficulty']:5} {('ok' if ok_i else 'MISS'):14} "
              f"{('ok' if r['trace'] == r['expected_tools'] else 'MISS'):5} "
              f"{('ok' if r['grounded'] else 'FAIL'):5} "
              f"{r['judge']['score'] if r.get('judge') else '-':<6} "
              f"{r['latency_ms']:>8.1f}  {note}")
        if verbose:
            print("    " + r["response"].replace("\n", "\n    ") + "\n")

    cols = list(by)
    print(f"\n{'metric':34}" + "".join(f"{c:>12}" for c in cols) + f"{'gate':>14}")
    print("-" * (34 + 12 * len(cols) + 14))
    for name in metrics.METRICS:
        rule = gates.get(name, {})
        gate = (f">= {rule['min']}" if "min" in rule else f"<= {rule['max']}" if "max" in rule
                else "")
        print(f"{name:34}" + "".join(f"{_fmt(by[c].get(name)):>12}" for c in cols) +
              f"{gate:>14}")
    print()
    if failures:
        print("THRESHOLD GATE: FAILED")
        for f in failures:
            print(f"  - {f}")
    else:
        print("THRESHOLD GATE: passed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["auto", "fake", "gemini"], default="auto")
    ap.add_argument("--judge", choices=["auto", "heuristic", "gemini"], default=None,
                    help="default: gemini judge when mode is gemini, heuristic otherwise")
    ap.add_argument("--cases", type=Path, default=HERE / "cases.yaml")
    ap.add_argument("--thresholds", type=Path, default=HERE / "thresholds.yaml")
    ap.add_argument("--out", type=Path, default=HERE / "reports")
    ap.add_argument("--only", nargs="*", help="run only these case ids")
    ap.add_argument("--verbose", "-v", action="store_true", help="print every answer")
    args = ap.parse_args(argv)

    llm = make_llm(args.mode)
    llm_mode = "fake" if llm.name == "fake" else "gemini"
    judge = make_judge(args.judge or ("gemini" if llm_mode == "gemini" else "heuristic"))
    bot = Assistant(llm=llm, tools=Toolbox.load())
    cases = yaml.safe_load(args.cases.read_text())["cases"]
    if args.only:
        cases = [c for c in cases if c["id"] in set(args.only)]
    print(f"Running {len(cases)} cases | agent LLM: {llm.name} | judge: {judge.name}")

    rows = []
    for case in cases:
        row = run_case(bot, case)
        j = judge(case, row)
        row["judge"] = {**j.model_dump(), "score": j.score}
        rows.append(row)

    summary = metrics.compute(rows)
    by = {"all": summary}
    for intent in ("compare", "complete", "add_to_cart"):
        by[intent] = metrics.compute([r for r in rows if r["expected_intent"] == intent])
    by["hard"] = metrics.compute([r for r in rows if r["difficulty"] == "hard"])

    gates = yaml.safe_load(args.thresholds.read_text()).get(llm_mode, {})
    failures = check_thresholds(summary, gates)
    print_report(rows, summary, by, gates, failures, args.verbose)

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "agent_llm": llm.name, "judge": judge.name, "n_cases": len(rows),
        "summary": summary, "breakdown": by, "thresholds": gates,
        "passed": not failures, "failures": failures,
        "cases": [{k: v for k, v in r.items() if k != "evidence"} for r in rows],
    }
    path = args.out / f"report-{llm_mode}.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"report: {path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
