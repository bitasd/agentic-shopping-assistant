"""The LangGraph state machine.

    START -> router -+-> compare_retrieve  -+-> compose -> validate -+-> respond -> END
                     |                       |      ^                 |
                     +-> complete_retrieve  -+      +--- retry once --+
                     |                       \\-> respond (nothing found)
                     +-> propose -> confirm (interrupt) -> apply_cart -> respond
                     +-> clarify -> respond

Retrieval is deterministic code (the LLM never picks tools freely): the router decides the
*intent*, and each intent has a fixed, inspectable tool sequence. That makes trajectories
testable and keeps the LLM's job to what it's good at: understanding the request and
writing the answer.
"""

from __future__ import annotations

import re

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agent import grounding
from agent.llm import LLM
from agent.state import AgentState
from agent.tools import Toolbox, ToolRun

MAX_GROUNDING_RETRIES = 1

CLARIFY_TEXT = ("I can help you **compare** a product with alternatives, **complete** your "
                "cart with items that go with it, or **add** something to your cart. "
                "For example: \"compare noise cancelling headphones under 200 dollars\".")


def _run_from(state: AgentState) -> ToolRun:
    return ToolRun(trace=list(state.get("trace", [])),
                   evidence=dict(state.get("evidence", {})),
                   derived_prices=list(state.get("derived_prices", [])))


def _run_update(run: ToolRun) -> dict:
    return {"trace": run.trace, "evidence": run.evidence, "derived_prices": run.derived_prices}


def build_graph(llm: LLM, tools: Toolbox, checkpointer: BaseCheckpointSaver | None = None):
    catalog = tools.catalog

    def summaries(ids):
        return [catalog.products[i].summary() for i in ids if i in catalog.products]

    # ------------------------------------------------------------------ nodes

    def router(state: AgentState) -> dict:
        msg = state["user_input"]
        decision = llm.route(msg, summaries(state.get("cart", {})),
                             summaries(state.get("focus_ids", [])))
        return {
            "messages": [HumanMessage(msg)],
            "intent": decision.intent,
            "product_query": decision.product_query,
            "max_price": decision.max_price,
            "quantity": decision.quantity,
            # reset per-turn fields (state persists across turns in a thread)
            "trace": [], "evidence": {}, "derived_prices": [], "context": {},
            "draft": "", "grounding_attempts": 0, "grounding_feedback": "",
            "grounding_report": {}, "proposal": [], "confirmed": None, "response": "",
        }

    def compare_retrieve(state: AgentState) -> dict:
        run = ToolRun()
        query = state.get("product_query", "")
        budget = state.get("max_price")
        hits = tools.search_catalog(run, query, k=1, max_price=budget) if query else []
        if query and not hits and budget:  # nothing under budget: anchor on best match anyway
            hits = tools.search_catalog(run, query, k=1)
        if not hits:
            return {**_run_update(run), "response": _not_found(query)}
        anchor = hits[0]
        subs = tools.get_substitutes(run, anchor["id"], k=3, max_price=budget)
        details = tools.get_product_details(run, [anchor["id"]] + [s["id"] for s in subs])
        return {**_run_update(run),
                "context": {"anchor": details[0], "alternatives": details[1:]}}

    def complete_retrieve(state: AgentState) -> dict:
        run = ToolRun()
        cart_ids = list(state.get("cart", {}))
        query = state.get("product_query", "")
        # Skip the search when the query only names items already in the cart (e.g. the
        # router echoing "P0064"): the cart is used anyway, so searching is wasted work.
        named = grounding.ID_RE.findall(query)
        if named and set(named) <= set(cart_ids) and not grounding.ID_RE.sub("", query).strip():
            query = ""
        if query:  # "what goes with an espresso machine?" -> treat it as (part of) the cart
            hits = tools.search_catalog(run, query, k=1)
            if hits and hits[0]["id"] not in cart_ids:
                cart_ids.append(hits[0]["id"])
        if not cart_ids:
            return {**_run_update(run), "response": _not_found(query) if query else
                    "Your cart is empty. Tell me what you're buying and I'll suggest what goes "
                    "with it."}
        cart = summaries(cart_ids)
        run.evidence.update({c["id"]: c for c in cart})  # the cart itself is ground truth
        comps = tools.get_complements(run, cart_ids, k=3)
        if not comps["items"]:
            return {**_run_update(run), "response": "I couldn't find strong complements for "
                    "your cart in our co-purchase data."}
        return {**_run_update(run), "context": {"cart": cart, **comps}}

    def compose(state: AgentState) -> dict:
        feedback = state.get("grounding_feedback") or None
        draft = llm.compose(state["intent"], state["user_input"], state["context"], feedback)
        return {"draft": draft}

    def validate(state: AgentState) -> dict:
        report = grounding.check(state["draft"], state.get("evidence", {}),
                                 [*state.get("derived_prices", []),
                                  *grounding.prices_in(state["user_input"])])
        attempts = state.get("grounding_attempts", 0)
        if report.ok:
            return {"response": state["draft"], "grounding_report": report.to_dict()}
        if attempts < MAX_GROUNDING_RETRIES:  # re-prompt once with specific feedback
            return {"grounding_attempts": attempts + 1, "grounding_feedback": report.feedback(),
                    "grounding_report": report.to_dict()}
        return {"response": grounding.strip(state["draft"], report),
                "grounding_report": {**report.to_dict(), "stripped": True}}

    def propose(state: AgentState) -> dict:
        run = ToolRun()
        query = state.get("product_query") or next(iter(state.get("focus_ids", [])), "")
        # in_stock_only: "add a yoga mat" should pick an available one. An explicit id
        # bypasses the filter, so "add P0005" still gets an honest out-of-stock answer.
        hits = tools.search_catalog(run, query, k=1, in_stock_only=True) if query else []
        if not hits:
            return {**_run_update(run), "response": _not_found(query)}
        p = hits[0]
        if not p["in_stock"]:
            return {**_run_update(run), "response": f"Sorry, {p['title']} ({p['id']}) is out "
                    f"of stock. Want me to find similar in-stock alternatives?"}
        change = {"id": p["id"], "title": p["title"], "price": p["price"],
                  "qty": state.get("quantity", 1)}
        return {**_run_update(run), "proposal": [change]}

    def confirm(state: AgentState) -> dict:
        # Human-in-the-loop. On first execution interrupt() pauses the graph and surfaces
        # this payload to the caller; on resume (Command(resume=...)) the node re-runs from
        # the top and interrupt() returns the human's answer instead. So: no side effects
        # before this call.
        lines = [f"{c['qty']} x {c['title']} ({c['id']}) at ${c['price']:.2f}"
                 for c in state["proposal"]]
        answer = interrupt({"type": "confirm_cart_changes", "proposal": state["proposal"],
                            "message": "Add to cart: " + "; ".join(lines) + "?"})
        approved = answer.get("approved") if isinstance(answer, dict) else answer
        return {"confirmed": bool(approved)}

    def apply_cart(state: AgentState) -> dict:
        if not state.get("confirmed"):
            return {"response": "No problem, I left your cart unchanged."}
        run = _run_from(state)
        result = tools.update_cart(run, state.get("cart", {}), state["proposal"])
        added = "; ".join(f"{c['qty']} x {c['title']} ({c['id']}) at ${c['price']:.2f}"
                          for c in state["proposal"])
        return {**_run_update(run), "cart": result["cart"],
                "response": f"Added {added}. Your cart now has {sum(result['cart'].values())} "
                            f"item(s), total ${result['total']:.2f}."}

    def clarify(state: AgentState) -> dict:
        return {"response": CLARIFY_TEXT}

    def respond(state: AgentState) -> dict:
        text = state["response"]
        ev = state.get("evidence", {})
        shown = list(dict.fromkeys(i for i in grounding.ID_RE.findall(text) if i in ev))
        out: dict = {"messages": [AIMessage(text)]}
        if shown:
            out["focus_ids"] = shown
        return out

    # ------------------------------------------------------------------ wiring

    g = StateGraph(AgentState)
    for name, fn in [("router", router), ("compare_retrieve", compare_retrieve),
                     ("complete_retrieve", complete_retrieve), ("compose", compose),
                     ("validate", validate), ("propose", propose), ("confirm", confirm),
                     ("apply_cart", apply_cart), ("clarify", clarify), ("respond", respond)]:
        g.add_node(name, fn)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", lambda s: {
        "compare": "compare_retrieve", "complete": "complete_retrieve",
        "add_to_cart": "propose"}.get(s["intent"], "clarify"),
        ["compare_retrieve", "complete_retrieve", "propose", "clarify"])
    has_response = lambda s: bool(s.get("response"))  # noqa: E731
    for node in ("compare_retrieve", "complete_retrieve"):
        g.add_conditional_edges(node, lambda s: "respond" if has_response(s) else "compose",
                                ["respond", "compose"])
    g.add_edge("compose", "validate")
    g.add_conditional_edges("validate", lambda s: "respond" if has_response(s) else "compose",
                            ["respond", "compose"])
    g.add_conditional_edges("propose", lambda s: "respond" if has_response(s) else "confirm",
                            ["respond", "confirm"])
    g.add_edge("confirm", "apply_cart")
    g.add_edge("apply_cart", "respond")
    g.add_edge("clarify", "respond")
    g.add_edge("respond", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())


def _not_found(query: str) -> str:
    q = re.sub(r"\s+", " ", query).strip()
    return f"I couldn't find a product matching \"{q}\". Could you describe it differently?" \
        if q else "Which product do you mean?"
