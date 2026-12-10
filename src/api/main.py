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


# Sync `def` endpoints on purpose: graph.invoke blocks (LLM calls), and FastAPI runs sync
# endpoints in a threadpool so one slow request doesn't stall the event loop.


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    bot: Assistant = app.state.assistant
    thread_id = req.thread_id or uuid.uuid4().hex
    if bot.pending(thread_id):
        raise HTTPException(409, "This conversation is waiting for /confirm.")
    try:
        return _public(bot.chat(thread_id, req.message))
    except Exception as e:  # LLM/provider failures shouldn't leak stack traces to clients
        log.exception("chat failed")
        raise HTTPException(502, f"Assistant error: {type(e).__name__}") from e


@app.post("/confirm", response_model=ChatResponse)
def confirm(req: ConfirmRequest) -> ChatResponse:
    try:
        return _public(app.state.assistant.confirm(req.thread_id, req.approved))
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
