"""LLM backends behind one small interface.

- GeminiLLM: langchain-google-genai, used when GOOGLE_API_KEY/GEMINI_API_KEY is set.
- FakeLLM:   deterministic rules + templates, so tests/CI run offline and reproducibly.

The graph only ever calls `route()` and `compose()`, so swapping backends never touches
graph code.
"""

from __future__ import annotations

import json
import os
import re
from typing import Literal, Protocol

from pydantic import BaseModel, Field

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


class RouteDecision(BaseModel):
    intent: Literal["compare", "complete", "add_to_cart", "clarify"] = Field(
        description="compare: user wants alternatives to / a comparison of a product. "
        "complete: user wants items that go with their cart or a product (accessories, "
        "bundle). add_to_cart: user wants to add/buy something. clarify: none of these.")
    product_query: str = Field(
        "", description="The product the user refers to, as short search keywords (e.g. "
        "'noise cancelling headphones'), or a product id like P0042 if they refer to a "
        "previously shown product ('the first one', 'that'). Empty if none.")
    max_price: float | None = Field(None, description="Budget ceiling in USD if stated.")
    quantity: int = Field(1, ge=1, le=10, description="Quantity for add_to_cart.")


class LLM(Protocol):
    name: str

    def route(self, message: str, cart: list[dict], focus: list[dict]) -> RouteDecision: ...

    def compose(self, task: Literal["compare", "complete"], message: str, data: dict,
                feedback: str | None = None) -> str: ...


# ----------------------------------------------------------------------------- prompts

ROUTER_PROMPT = """You route messages for a shopping assistant. Classify the user's intent and
extract the referenced product.

Current cart: {cart}
Products shown in the previous answer (in order): {focus}

If the user refers to a previously shown product ("the first one", "that one", "the cheaper
one"), put its product id in product_query.

A product category alone is enough to compare: for "which bluetooth speaker should I get?" or
"help me choose a burr grinder", use compare with the category as product_query. Use clarify
only when the message asks for no shopping action at all.

For complete: if the user asks about their cart or setup without naming a product that is
not in it ("what else do I need?", "complete my setup"), leave product_query empty; the cart
is used automatically.

User message: {message}"""

COMPOSE_SYSTEM = """You are a concise, helpful shopping assistant. You will get product DATA
returned by catalog tools as JSON. Hard rules:
- Mention ONLY products present in DATA. Never invent products, ids, prices or attributes.
- Every time you mention a product, include its id in parentheses, e.g. (P0042).
- Write prices exactly as in DATA with a dollar sign and two decimals, e.g. $129.99.
- Keep it under 180 words. Use markdown."""

COMPARE_TASK = """Task: the user asked: "{message}"
DATA has the product they asked about ("anchor") and in-stock alternatives, with attributes
and review snippets. Produce:
1. A markdown comparison table: one row per product; columns: Product (title + id), Price,
   Rating, and the 2-3 attributes that differ most between them.
2. One short paragraph summarising what reviewers say and the trade-offs.
3. A one-line recommendation that fits the user's stated needs/budget.

DATA:
{data}"""

COMPLETE_TASK = """Task: the user asked: "{message}"
DATA has the user's cart and complementary items mined from co-purchase data ("source":
item_cooccurrence = these exact items are often bought together; type_cooccurrence = this
kind of product is often bought with the cart's products). Produce:
1. A short bulleted bundle: one bullet per item with title, id, price, and a one-sentence
   reason it complements the cart (use the source to explain).
2. The bundle total exactly as given in DATA ("bundle_total").
3. A one-line invitation to add any of them to the cart.

DATA:
{data}"""


# ----------------------------------------------------------------------------- Gemini


class GeminiLLM:
    def __init__(self, model: str | None = None, temperature: float = 0.0):
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.model_name = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.name = f"gemini:{self.model_name}"
        # Gemini 3 "thinks" before answering; routing and short write-ups don't need much.
        # "low" cuts latency a lot. GEMINI_THINKING overrides (minimal|low|medium|high).
        self.chat = ChatGoogleGenerativeAI(model=self.model_name, temperature=temperature,
                                           retries=2, request_timeout=30,
                                           thinking_level=os.getenv("GEMINI_THINKING", "low"))
        self.router = self.chat.with_structured_output(RouteDecision)

    def route(self, message: str, cart: list[dict], focus: list[dict]) -> RouteDecision:
        fmt = lambda ps: json.dumps([{"id": p["id"], "title": p["title"]} for p in ps]) or "[]"  # noqa: E731
        return self.router.invoke(ROUTER_PROMPT.format(
            cart=fmt(cart), focus=fmt(focus), message=message))

    def compose(self, task, message, data, feedback=None) -> str:
        tmpl = COMPARE_TASK if task == "compare" else COMPLETE_TASK
        prompt = tmpl.format(message=message, data=json.dumps(data, indent=1))
        if feedback:
            prompt += f"\n\nIMPORTANT, fix this problem with your previous answer: {feedback}"
        return self.chat.invoke([("system", COMPOSE_SYSTEM), ("human", prompt)]).text


# ----------------------------------------------------------------------------- Fake

_WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "a couple": 2}
_ORDINAL = {"first": 0, "second": 1, "third": 2, "fourth": 3, "last": -1,
            "1st": 0, "2nd": 1, "3rd": 2}
_ADD = re.compile(r"\b(add|put|buy|purchase|order|i'?ll take|throw in)\b")
_COMPARE = re.compile(r"\b(compare|vs\.?|versus|alternatives?|similar|instead of|cheaper|"
                      r"other options|better than|like the|differences?|which .* better)\b")
_COMPLETE = re.compile(r"\b(go(es)? with|pair(s)? with|accessor(y|ies)|bundle|complete|"
                       r"what else|need with|missing|complement|to go along)\b")
_FILLER = re.compile(
    r"\b(add|put|buy|purchase|order|i'?ll take|throw in|to|my|the|cart|basket|please|compare|"
    r"vs\.?|versus|alternatives?|similar|instead of|cheaper|other options|better than|like|"
    r"differences?|show|me|find|some|any|what|else|goes?|go|with|pairs?|accessor(y|ies)|"
    r"bundle|complete|need|for|i|a|an|and|of|it|that|this|one|ones|those|under|below|less than|"
    r"budget|max|around|can you|could you|should|get|which|is|are|do|does|have|want|looking|"
    r"\d+x|x\d+|two|three|four|five|first|second|third|last|recommend|suggest|"
    r"options?|items?|products?|something|stuff|things?|also|too|of them|missing|"
    r"complement|along|in|on|there|here|suggestions?|anything|these|am|my|well)\b|\$?\d+(\.\d+)?|[?!.,]")


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


class FakeLLM:
    """Deterministic stand-in for an LLM.

    route(): keyword rules (deliberately simple, so evals show realistic misroutes).
    compose(): markdown templates filled from tool data.
    `hallucinate=n` makes the first n compose() calls cite a non-existent product, to
    exercise the grounding validator in tests.
    """

    name = "fake"

    def __init__(self, hallucinate: int = 0):
        self.hallucinate = hallucinate
        self.compose_calls = 0

    def route(self, message, cart, focus) -> RouteDecision:
        m = message.lower()
        if _ADD.search(m):
            intent = "add_to_cart"
        elif _COMPARE.search(m):
            intent = "compare"
        elif _COMPLETE.search(m):
            intent = "complete"
        else:
            intent = "clarify"

        max_price = None
        if mp := re.search(r"(?:under|below|less than|max|budget(?: of)?|up to)\s*\$?(\d+)", m):
            max_price = float(mp.group(1))
        qty = 1
        if q := re.search(r"\b(\d+)\s*x\b|\bx\s*(\d+)\b|\b(\d+)\s+(?=[a-z])", m):
            qty = int(next(g for g in q.groups() if g))
        for w, n in _WORDNUM.items():
            if re.search(rf"\b{w}\b", m):
                qty = n
        query = ""
        if ids := re.findall(r"\bp\d{4}\b", m):
            query = ids[0].upper()
        else:
            for word, idx in _ORDINAL.items():
                if re.search(rf"\b{word}\b", m) and focus:
                    query = focus[idx]["id"] if -len(focus) <= idx < len(focus) else ""
                    break
            else:
                cleaned = _FILLER.sub(" ", re.sub(r"\b\w+'\w+\b", " ", m))
                query = " ".join(w for w in cleaned.split() if len(w) > 2)
            if not query and focus and re.search(r"\b(it|that|this|them)\b", m):
                query = focus[0]["id"]
        return RouteDecision(intent=intent, product_query=query, max_price=max_price,
                             quantity=max(1, min(qty, 10)))

    def compose(self, task, message, data, feedback=None) -> str:
        self.compose_calls += 1
        text = self._compare(data) if task == "compare" else self._complete(data)
        if self.compose_calls <= self.hallucinate:
            text += "\nYou might also like the Acme Ultra Widget (P9999) at $19.99."
        return text

    @staticmethod
    def _compare(data: dict) -> str:
        rows = [data["anchor"], *data["alternatives"]]
        # Attributes present on every row, most varied first (what actually differs).
        keys = [k for k in rows[0]["attributes"] if all(k in r["attributes"] for r in rows)]
        keys.sort(key=lambda k: -len({json.dumps(r["attributes"][k]) for r in rows}))
        keys = keys[:3]
        head = "| Product | Price | Rating | " + " | ".join(k.replace("_", " ") for k in keys)
        lines = [head + " |", "|" + "---|" * (3 + len(keys))]
        for r in rows:
            attrs = " | ".join(str(r["attributes"][k]) for k in keys)
            lines.append(f"| {r['title']} ({r['id']}) | ${r['price']:.2f} | {r['rating']} | "
                         f"{attrs} |")
        alts = data["alternatives"]
        best = max(rows, key=lambda r: r["rating"])
        cheapest = min(rows, key=lambda r: r["price"])
        out = [f"Here's how the {data['anchor']['title']} ({data['anchor']['id']}) compares "
               f"with {len(alts)} in-stock alternatives:", "", *lines, ""]
        for r in rows:
            out.append(f"- {r['title']} ({r['id']}): reviewers say \"{r['reviews'][0]}\"")
        out += ["", f"**Recommendation:** best rated is {best['title']} ({best['id']}, "
                f"{best['rating']}★); lowest price is {cheapest['title']} ({cheapest['id']}) "
                f"at ${cheapest['price']:.2f}."]
        return "\n".join(out)

    @staticmethod
    def _complete(data: dict) -> str:
        cart = ", ".join(f"{c['title']} ({c['id']})" for c in data["cart"])
        out = [f"To go with your {cart}, I'd add:", ""]
        for i in data["items"]:
            why = ("shoppers who bought your items often bought this exact item"
                   if i["source"] == "item_cooccurrence"
                   else f"{_article(i['product_type'])} {i['product_type']} is a common "
                   "add-on for what's in your cart")
            out.append(f"- **{i['title']}** ({i['id']}) at ${i['price']:.2f}: {why}.")
        out += ["", f"Bundle total: ${data['bundle_total']:.2f}.",
                "Want me to add any of these to your cart?"]
        return "\n".join(out)


def make_llm(mode: str | None = None) -> LLM:
    """mode: 'fake' | 'gemini' | 'auto' (default: env LLM_MODE or 'auto').
    auto = Gemini if an API key is present, else Fake."""
    mode = (mode or os.getenv("LLM_MODE", "auto")).lower()
    has_key = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    if mode == "gemini" or (mode == "auto" and has_key):
        return GeminiLLM()
    return FakeLLM()
