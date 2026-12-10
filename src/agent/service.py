"""Assistant: the one entry point used by the CLI, the API and the evals."""

from __future__ import annotations

import time
from typing import Any

from langgraph.types import Command

from agent.graph import build_graph
from agent.llm import LLM, make_llm
from agent.tools import Toolbox


class NoPendingConfirmation(Exception):
    pass


class Assistant:
    def __init__(self, llm: LLM | None = None, tools: Toolbox | None = None):
        self.llm = llm or make_llm()
        self.tools = tools or Toolbox.load()
        self.graph = build_graph(self.llm, self.tools)

    def _config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def chat(self, thread_id: str, message: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        out = self.graph.invoke({"user_input": message}, self._config(thread_id))
        return self._result(thread_id, out, t0)

    def confirm(self, thread_id: str, approved: bool) -> dict[str, Any]:
        if not self.pending(thread_id):
            raise NoPendingConfirmation(thread_id)
        t0 = time.perf_counter()
        out = self.graph.invoke(Command(resume={"approved": approved}), self._config(thread_id))
        return self._result(thread_id, out, t0)

    def set_cart(self, thread_id: str, cart: dict[str, int]) -> None:
        """Seed a thread's cart directly (used by evals and demos)."""
        self.graph.update_state(self._config(thread_id), {"cart": cart})

    def pending(self, thread_id: str) -> dict | None:
        snap = self.graph.get_state(self._config(thread_id))
        return snap.interrupts[0].value if snap.interrupts else None

    def _result(self, thread_id: str, out: dict, t0: float) -> dict[str, Any]:
        interrupts = out.get("__interrupt__") or []
        pending = interrupts[0].value if interrupts else None
        return {
            "thread_id": thread_id,
            "response": pending["message"] if pending else out.get("response", ""),
            "intent": out.get("intent"),
            "pending_confirmation": pending,
            "trace": [c["tool"] for c in out.get("trace", [])],
            "tool_calls": out.get("trace", []),
            "evidence": out.get("evidence", {}),
            "derived_prices": out.get("derived_prices", []),
            "grounding": out.get("grounding_report", {}),
            "grounding_attempts": out.get("grounding_attempts", 0),
            "cart": out.get("cart", {}),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
