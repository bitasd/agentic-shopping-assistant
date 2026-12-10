"""LLM-as-judge for answer helpfulness, with an explicit rubric.

Two judges share the same rubric and output shape:
- GeminiJudge: a real LLM scores each criterion and explains why.
- HeuristicJudge: deterministic rule-based proxy for offline/CI runs. It checks the
  *observable* parts of the rubric (right format, products cited, budget respected...). It
  can't judge whether the prose is actually helpful, so treat mock-mode judge scores as a
  smoke test, not a quality measurement.
"""

from __future__ import annotations

import json
import os
import re

from pydantic import BaseModel, Field

from agent.grounding import ID_RE, PRICE_RE

# Each criterion is scored 1-5; the overall score is their mean.
RUBRIC = {
    "relevance": "Addresses what the user actually asked (right intent, right product type, "
                 "respects stated constraints such as budget or quantity).",
    "specificity": "Uses concrete data from the tool results (product names/ids, prices, "
                   "attributes, review evidence) rather than generic advice.",
    "actionability": "Leaves the user with a clear next step: a recommendation, a bundle to "
                     "add, or an explicit confirmation of what changed in the cart.",
    "clarity": "Well organised and concise; uses a table for comparisons and lists for "
               "bundles; no filler or repetition.",
}
SCALE = ("5 = excellent, nothing important missing; 4 = good, minor gaps; 3 = acceptable but "
         "clearly improvable; 2 = weak, misses key parts of the request; 1 = unhelpful or wrong.")

JUDGE_PROMPT = """You are grading a shopping assistant's answer. Score each criterion from 1 to 5.

Rubric:
{rubric}
Scale: {scale}

Grade ONLY helpfulness. Factual grounding is checked separately, but if the answer
contradicts the tool data, lower `specificity`.

User request: {request}
What a good answer does (reference): {reference}
Tool data available to the assistant (JSON): {evidence}

Assistant answer:
<<<
{answer}
>>>"""


class Judgement(BaseModel):
    relevance: int = Field(ge=1, le=5)
    specificity: int = Field(ge=1, le=5)
    actionability: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    rationale: str = Field(description="One or two sentences explaining the scores.")

    @property
    def score(self) -> float:
        return round((self.relevance + self.specificity + self.actionability + self.clarity) / 4,
                     2)


class GeminiJudge:
    def __init__(self, model: str | None = None):
        from langchain_google_genai import ChatGoogleGenerativeAI

        from agent.llm import DEFAULT_GEMINI_MODEL

        self.model_name = model or os.getenv("JUDGE_MODEL") or os.getenv(
            "GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.name = f"gemini:{self.model_name}"
        self.llm = ChatGoogleGenerativeAI(model=self.model_name, temperature=0,
                                          retries=2).with_structured_output(Judgement)

    def __call__(self, case: dict, result: dict) -> Judgement:
        rubric = "\n".join(f"- {k}: {v}" for k, v in RUBRIC.items())
        evidence = json.dumps(list(result["evidence"].values()))[:12000]
        return self.llm.invoke(JUDGE_PROMPT.format(
            rubric=rubric, scale=SCALE, request=case["input"], reference=case["reference"],
            evidence=evidence, answer=result["response"]))


class HeuristicJudge:
    """Rule-based proxy for the rubric. Each criterion starts at 5 and loses points for
    observable failures."""

    name = "heuristic"

    def __call__(self, case: dict, result: dict) -> Judgement:
        text, intent = result["response"], case["expected_intent"]
        ev = result["evidence"]
        cited = [i for i in dict.fromkeys(ID_RE.findall(text)) if i in ev]
        notes = []

        relevance = 5
        if result["intent"] != intent:
            relevance -= 3
            notes.append(f"handled as {result['intent']} instead of {intent}")
        budget = _budget(case["input"])
        if budget and any(ev[i]["price"] > budget for i in cited):
            relevance -= 2
            notes.append("cites products over the stated budget")

        specificity = 5 if cited else 2
        if intent == "compare" and len(cited) < 3:
            specificity -= 1
            notes.append("compares fewer than 3 products")
        if not PRICE_RE.search(text):
            specificity -= 1

        actionability = 5
        if intent == "compare" and "recommend" not in text.lower():
            actionability -= 2
            notes.append("no recommendation")
        if intent == "complete" and "total" not in text.lower():
            actionability -= 1
        if intent == "add_to_cart" and not re.search(r"\b(added|unchanged|out of stock)\b",
                                                     text.lower()):
            actionability -= 2
            notes.append("no clear cart outcome")

        clarity = 5
        words = len(text.split())
        if words > 250:
            clarity -= 1
        if intent == "compare" and "|---" not in text:
            clarity -= 2
            notes.append("no comparison table")
        if "could not be verified" in text:
            clarity -= 1

        clamp = lambda x: max(1, min(5, x))  # noqa: E731
        return Judgement(relevance=clamp(relevance), specificity=clamp(specificity),
                         actionability=clamp(actionability), clarity=clamp(clarity),
                         rationale="; ".join(notes) or "meets all observable rubric checks")


def _budget(text: str) -> float | None:
    m = re.search(r"(?:under|below|less than|budget(?: of)?|up to)\s*\$?(\d+)", text.lower())
    return float(m.group(1)) if m else None


def make_judge(mode: str = "auto"):
    has_key = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    if mode == "gemini" or (mode == "auto" and has_key):
        return GeminiJudge()
    return HeuristicJudge()
