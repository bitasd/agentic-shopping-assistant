"""HTTP API.

    uv run uvicorn api.main:app --reload --port 8080

POST /chat     {"message": "...", "thread_id": "optional"}  -> answer, or a pending confirmation
POST /confirm  {"thread_id": "...", "approved": true}       -> resumes the interrupted graph
GET  /health                                                -> liveness + which LLM/artifacts
GET  /                                                      -> minimal chat demo page
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent.llm import make_llm
from agent.service import Assistant, NoPendingConfirmation
from agent.tools import Toolbox

log = logging.getLogger("api")
STATIC = Path(__file__).parent / "static"
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load catalog, FAISS index and co-occurrence matrices once per process (not per request).
    app.state.assistant = Assistant(llm=make_llm(), tools=Toolbox.load(DATA_DIR, ARTIFACTS_DIR))
    manifest = ARTIFACTS_DIR / "manifest.json"
    app.state.manifest = json.loads(manifest.read_text()) if manifest.exists() else {}
    log.info("assistant ready: llm=%s", app.state.assistant.llm.name)
    yield


app = FastAPI(title="Shopping Assistant", version="0.1.0", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    thread_id: str | None = Field(None, max_length=100,
                                  description="Omit to start a new conversation.")


class ConfirmRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100)
    approved: bool


class ChatResponse(BaseModel):
    thread_id: str
    response: str
    intent: str | None
    pending_confirmation: dict | None
    cart: dict[str, int]
    trace: list[str]
    latency_ms: float


def _public(result: dict) -> ChatResponse:
    return ChatResponse(**{k: result[k] for k in ChatResponse.model_fields})


def log_turn(event: str, thread_id: str, result: dict | None = None, **extra) -> None:
    """One JSON line per turn on stdout.

    Cloud Run sends stdout to Cloud Logging, which parses a JSON line into searchable fields
    (`jsonPayload.intent`, `jsonPayload.latency_ms`, ...) and reads `severity` as the log level.
    That's enough to filter, count and chart turns without a metrics library. No message text
    or cart contents are logged, only behaviour.
    """
    r = result or {}
    grounding = r.get("grounding") or {}
    line = {
        "severity": extra.pop("severity", "INFO"),
        "message": f"{event} intent={r.get('intent')} {r.get('latency_ms', 0):.0f}ms",
        "event": event,                                    # chat | confirm | chat_error
        "thread_id": thread_id,
        "intent": r.get("intent"),
        "tools": r.get("trace"),
        "latency_ms": r.get("latency_ms"),
        "grounding_attempts": r.get("grounding_attempts"),  # 2 = the checker forced a rewrite
        "grounding_ok": grounding.get("ok"),
        "pending_confirmation": bool(r.get("pending_confirmation")),
        "llm": app.state.assistant.llm.name,
        **extra,
    }
    print(json.dumps(line, default=str), flush=True)


# Sync `def` endpoints on purpose: graph.invoke blocks (LLM calls), and FastAPI runs sync
# endpoints in a threadpool so one slow request doesn't stall the event loop.


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    bot: Assistant = app.state.assistant
    thread_id = req.thread_id or uuid.uuid4().hex
    if bot.pending(thread_id):
        raise HTTPException(409, "This conversation is waiting for /confirm.")
    try:
        result = bot.chat(thread_id, req.message)
        log_turn("chat", thread_id, result)
        return _public(result)
    except Exception as e:  # LLM/provider failures shouldn't leak stack traces to clients
        log.exception("chat failed")
        log_turn("chat_error", thread_id, severity="ERROR", error=type(e).__name__)
        raise HTTPException(502, f"Assistant error: {type(e).__name__}") from e


@app.post("/confirm", response_model=ChatResponse)
def confirm(req: ConfirmRequest) -> ChatResponse:
    try:
        result = app.state.assistant.confirm(req.thread_id, req.approved)
        log_turn("confirm", req.thread_id, result, approved=req.approved)  # -> accept rate
        return _public(result)
    except NoPendingConfirmation as e:
        raise HTTPException(409, "Nothing to confirm in this conversation.") from e


@app.get("/health")  # not /healthz: Cloud Run reserves URL paths ending in "z"
def health() -> dict:
    return {"status": "ok", "llm": app.state.assistant.llm.name,
            "artifacts": app.state.manifest.get("catalog_sha"),
            "built_at": app.state.manifest.get("built_at")}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
