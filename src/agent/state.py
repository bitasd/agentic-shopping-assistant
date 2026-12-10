"""Typed graph state.

Per-turn fields (intent, trace, evidence, draft, ...) are reset by the router at the start
of every turn. `cart`, `focus_ids` and `messages` persist across turns in a thread via the
checkpointer.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages

Intent = Literal["compare", "complete", "add_to_cart", "clarify"]


class ToolCall(TypedDict):
    tool: str
    args: dict


class CartChange(TypedDict):
    id: str
    title: str
    price: float
    qty: int


class AgentState(TypedDict, total=False):
    # --- persistent across turns ---
    messages: Annotated[list[AnyMessage], add_messages]
    cart: dict[str, int]  # product id -> quantity
    focus_ids: list[str]  # products shown in the last answer ("add the first one")

    # --- per turn ---
    user_input: str
    intent: Intent
    product_query: str  # what the user referred to, as extracted by the router
    max_price: float | None
    quantity: int
    trace: list[ToolCall]  # every tool call this turn, in order (used by evals)
    evidence: dict[str, dict]  # product id -> tool output for that product (grounding source)
    derived_prices: list[float]  # numbers tools computed (e.g. bundle total), also grounded
    context: dict  # tool data handed to the LLM for composing the answer
    draft: str
    grounding_attempts: int
    grounding_feedback: str
    grounding_report: dict
    proposal: list[CartChange]
    confirmed: bool | None
    response: str
