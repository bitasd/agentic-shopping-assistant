"""Metric definitions. Each takes the list of per-case result rows produced by evals.run.

See evals/README.md for what each metric catches and where it falls short.
"""

from __future__ import annotations

import math


def _rate(xs: list[bool]) -> float | None:
    return round(sum(xs) / len(xs), 3) if xs else None


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (no interpolation): the smallest value with at least q% of
    observations at or below it. With 30 samples, p95 is the 29th-ranked value."""
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(q / 100 * len(s)) - 1)]


def intent_accuracy(rows):
    return _rate([r["intent"] == r["expected_intent"] for r in rows])


def trajectory_accuracy(rows):
    """Exact match of the ordered tool sequence (end-to-end, so misroutes count as misses)."""
    return _rate([r["trace"] == r["expected_tools"] for r in rows])


def trajectory_accuracy_given_intent(rows):
    """Same, only over correctly routed cases: isolates pipeline bugs from router errors."""
    return _rate([r["trace"] == r["expected_tools"] for r in rows
                  if r["intent"] == r["expected_intent"]])


def groundedness_rate(rows):
    """Share of final answers where every product id/price is backed by tool output
    (re-checked independently of the in-graph validator)."""
    return _rate([r["grounded"] for r in rows])


def first_draft_groundedness(rows):
    """Share of LLM-composed answers grounded on the FIRST draft, i.e. before the validator
    had to intervene. Measures how much the model hallucinates; the gap to
    groundedness_rate is what the validator buys you."""
    return _rate([r["grounding_attempts"] == 0 for r in rows if r["composed"]])


def validator_strip_rate(rows):
    return _rate([r["stripped"] for r in rows if r["composed"]])


def judge_mean(rows):
    xs = [r["judge"]["score"] for r in rows if r.get("judge")]
    return round(sum(xs) / len(xs), 2) if xs else None


def judge_pass_rate(rows, pass_at: float = 4.0):
    return _rate([r["judge"]["score"] >= pass_at for r in rows if r.get("judge")])


def latency_p50(rows):
    return percentile([r["latency_ms"] for r in rows], 50)


def latency_p95(rows):
    return percentile([r["latency_ms"] for r in rows], 95)


METRICS = {
    "intent_accuracy": intent_accuracy,
    "trajectory_accuracy": trajectory_accuracy,
    "trajectory_accuracy_given_intent": trajectory_accuracy_given_intent,
    "groundedness_rate": groundedness_rate,
    "first_draft_groundedness": first_draft_groundedness,
    "validator_strip_rate": validator_strip_rate,
    "judge_mean": judge_mean,
    "judge_pass_rate": judge_pass_rate,
    "latency_p50_ms": latency_p50,
    "latency_p95_ms": latency_p95,
}


def compute(rows) -> dict:
    return {name: fn(rows) for name, fn in METRICS.items()}
