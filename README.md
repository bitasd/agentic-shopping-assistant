# Agentic Shopping Assistant

A LangGraph agent on top of a small, testable cart recommender. It can **compare** a product
with alternatives, **complete** a cart with items that go with it, and **add** to cart with a
human-in-the-loop confirmation. Every product id and price it says is checked against tool
output before it reaches the user. A 30-case eval suite gates CI, and the app deploys to
Google Cloud Run.

![demo](docs/demo.gif)
<!-- TODO: record the chat page (e.g. with Kap) and save as docs/demo.gif -->

## The problem

Shopping assistants built on LLMs fail in two expensive ways: they **invent** products and
prices, and they **take actions** (like changing a cart) the user didn't approve. This project
explores a pattern that addresses both:

- **The LLM doesn't own the facts.** Recommendations come from plain, unit-tested Python
  (embeddings + FAISS for substitutes, co-occurrence lift for complements). The LLM routes
  the request and writes the answer, and a **grounding validator** rejects any id or price
  that a tool didn't return.
- **The LLM can't act alone.** Cart changes pause the graph with a LangGraph `interrupt` and
  only resume after an explicit confirmation.
- **It's measured.** Intent accuracy, trajectory accuracy, groundedness, LLM-as-judge
  helpfulness and latency run on every PR, with thresholds that fail the build.

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline build (python -m recsys.build)"]
        D[(catalog.parquet<br/>carts.parquet)] --> E[sentence-transformers<br/>embeddings]
        E --> F[FAISS index]
        D --> C[co-occurrence<br/>+ lift matrix]
    end

    subgraph serve["Cloud Run container (FastAPI)"]
        API[/POST /chat · POST /confirm/] --> R
        subgraph graph["LangGraph agent · MemorySaver checkpointer"]
            R{intent_router} -->|compare| CR[search → substitutes → details]
            R -->|complete| KR[search? → complements]
            R -->|add_to_cart| P[propose change]
            CR --> W[LLM compose]
            KR --> W
            W --> V{grounding<br/>validator}
            V -->|ungrounded, 1st time| W
            V -->|ok / strip| OUT[respond]
            P --> I[[interrupt:<br/>human confirms]]
            I --> U[update cart] --> OUT
        end
    end

    F -.loaded at startup.-> CR
    C -.loaded at startup.-> KR
    W <--> G[(Gemini<br/>or fake LLM)]
    R <--> G
```

**Main design choices**

| Choice | Why |
|---|---|
| Fixed tool sequence per intent (not free-form tool calling) | Trajectories are deterministic and testable, and the LLM can't skip retrieval. Free tool-calling becomes worth it once there are many more tools. |
| Typed `AgentState` with per-turn fields reset by the router | Persistent fields (cart, messages, last-shown products) survive across turns. Per-turn trace/evidence never leak between turns. |
| Grounding validator: re-prompt once with specific feedback, then strip lines | One retry fixes most slips cheaply. Stripping guarantees nothing unverified ships, at the cost of a shorter answer. |
| Embeddings built offline; keyword search for resolving mentions at runtime | Keeps torch out of the serving image (much smaller, faster cold starts). The trade-off is weaker free-text matching. |
| Co-occurrence lift with min-support + product-type backoff | Lift finds "bought together beyond chance". The backoff covers sparse, expensive items. |
| Deterministic `FakeLLM` behind the same interface as Gemini | Tests and the CI eval gate run offline, free, and reproducibly. |

## Repository layout

```
src/recsys/   data.py (seeded synthetic data) · catalog.py · substitutes.py · complements.py · build.py
src/agent/    state.py · llm.py (Gemini + Fake) · tools.py · grounding.py · graph.py · service.py · cli.py
src/api/      main.py (FastAPI) · static/index.html (chat demo)
evals/        cases.yaml · metrics.py · judge.py · run.py · thresholds.yaml · README.md
tests/        recommender, grounding, agent, eval-harness and API tests
deploy/       deploy.sh · README.md (Cloud Run walkthrough, WIF setup)
Dockerfile    multi-stage, slim, non-root (every line commented)
.github/workflows/ci.yml   lint · tests · eval gate · docker smoke test · optional deploy
```

## Run it locally

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is installed by uv automatically.

```bash
make setup          # uv sync --extra build
make build          # embeddings + FAISS + co-occurrence → artifacts/  (~10 s)
make test           # 40 tests, offline
make eval           # 30-case eval suite with the fake LLM, prints tables, writes JSON

make cli            # chat in the terminal (fake LLM unless GOOGLE_API_KEY is set)
make serve          # http://localhost:8080: chat page + API

export GOOGLE_API_KEY=...       # from Google AI Studio
make cli                        # now uses Gemini (GEMINI_MODEL overrides the default model)
make eval-live                  # Gemini agent + Gemini judge
```

API:

```bash
curl -s localhost:8080/chat -H 'content-type: application/json' \
  -d '{"message": "add P0042 to my cart", "thread_id": "t1"}'
# → {"pending_confirmation": {"type": "confirm_cart_changes", "proposal": [...]}, ...}
curl -s localhost:8080/confirm -H 'content-type: application/json' \
  -d '{"thread_id": "t1", "approved": true}'
```

Docker: `make docker-build && make docker-run`. Deploy: `PROJECT_ID=... make deploy`
(see [deploy/README.md](deploy/README.md)).

## Eval results

Full methodology, metric definitions, and each metric's blind spots: **[evals/README.md](evals/README.md)**.

**Gemini mode** (`gemini-3.8-flash` agent, thinking level low, Gemini judge), 30 cases:

| metric | all | compare | complete | add_to_cart | hard cases | CI gate |
|---|---|---|---|---|---|---|
| intent accuracy | 100% | 100% | 100% | 100% | 100% | ≥ 90% |
| trajectory accuracy | 100% | 100% | 100% | 100% | 100% | ≥ 85% |
| groundedness (final / first draft) | 100% / 100% | | | | | = 100% / ≥ 90% |
| judge mean (1–5) | 4.97 | 5.0 | 5.0 | 4.89 | 5.0 | ≥ 4.0 |
| latency p50 / p95 | 5.4 / 7.7 s | 6.4 / 9.0 s | 5.3 / 7.7 s | 1.8 / 2.3 s | | p95 ≤ 12 s |

The first Gemini run scored 83% trajectory accuracy and failed the gate. The eval exposed two
real bugs, both fixed in the agent rather than by loosening the tests: the router echoed cart
item ids as a search query (a redundant `search_catalog` call), and it asked a clarifying
question for "Which bluetooth speaker should I get?" instead of comparing speakers (judge
1.25/5). Caveat: these fixes were made against the same 30 cases, so 100% is optimistic. A
held-out set of new paraphrases is the honest next check.

**Mock mode** (keyword router + heuristic judge; what CI runs offline on every PR):

| metric | all | compare | complete | add_to_cart | hard cases | CI gate |
|---|---|---|---|---|---|---|
| intent accuracy | 76.7% | 63.6% | 80.0% | 88.9% | 33.3% | ≥ 73% |
| trajectory accuracy | 70.0% | 63.6% | 60.0% | 88.9% | 11.1% | ≥ 66% |
| groundedness | 100% | 100% | 100% | 100% | 100% | = 100% |
| judge mean (1–5) | 4.42 | 4.00 | 4.72 | 4.61 | 3.53 | ≥ 4.2 |

These check pipeline correctness, not language quality. The gap to Gemini on hard cases
(33% → 100% intent) is what the LLM router buys.

**Recommender (offline, no LLM)**: held-out carts, hide one item, recommend 5
(`make eval-recsys`):

| | hit rate@5 | type hit rate@5 | MRR@5 |
|---|---|---|---|
| **complements (lift)** | **15.0%** | **87.4%** | **0.109** |
| popularity baseline | 8.1% | 26.2% | 0.034 |
| random baseline | 1.2% | 17.7% | 0.005 |

What the evals caught during development (all fixed and covered by tests):
- The grounding check flagged budget echoes ("under your $200 budget") as hallucinated
  prices, so the validator would have stripped correct sentences.
- The price parser read `$1349.49` as `$134`, so every price above $999 without a thousands
  separator would have been flagged.
- "Add a yoga mat" picked the top-rated mat even when it was out of stock, while
  in-stock ones existed.

## What I'd do in production

**State and scaling**
- **Postgres checkpointer on Cloud SQL** (`langgraph-checkpoint-postgres`). Today's
  `MemorySaver` forces `max-instances=1` and loses every conversation on scale-to-zero or
  deploy (see [deploy/README.md](deploy/README.md#why-max-instances1-the-in-memory-checkpointer-trade-off)).
  A shared checkpointer makes instances stateless, so autoscaling, HA, and safe rollouts all work.
  Add a TTL / cleanup job for abandoned threads.
- **Real cart service** behind an idempotent API: `update_cart` takes an idempotency key
  derived from the interrupt id, so a retried `/confirm` can't double-add.

**Recommender data and artifacts**
- **Versioned artifacts in GCS**: `gs://…/recsys/<catalog_sha>/{faiss.index,cooc.npz,manifest.json}`,
  built by a scheduled pipeline (Cloud Run Job / Vertex Pipelines) and loaded at startup by
  version from an env var. Rollback becomes a config change, and the image no longer changes
  when data changes.
- **Vertex AI Vector Search** instead of in-process FAISS once the catalog outgrows memory
  or needs real-time updates (stock changes, new items). Filtering on `in_stock`/category
  then happens at query time on the index side.
- Embed queries at runtime (a small embedding endpoint, or the Gemini embedding API) to
  replace keyword search for resolving free-text mentions.
- Complements from real sessions with time decay, plus an offline metric (recall@k on
  held-out carts) gating artifact promotion.

**Release safety**
- **Canary rollouts**: deploy with `--no-traffic`, shift 5% → 25% → 100% with
  `gcloud run services update-traffic`, and auto-roll back on error rate, p95 latency, or
  online groundedness regressions. Run `make eval-live` against the canary revision URL before
  shifting traffic.
- **Terraform** for everything `deploy.sh` does imperatively (Artifact Registry, service
  accounts, IAM, secrets, Cloud Run, WIF pool, Cloud SQL, budgets), with plan-on-PR and
  apply-on-merge.
- Pin the Gemini model version and re-baseline evals on any model or prompt change.

**Observability**
- **Tracing**: OpenTelemetry spans per graph node and tool call, exported to Cloud Trace (or
  LangSmith for LLM-specific views: prompts, tokens, retries). Each trace is tagged with
  thread id, intent, revision, and model.
- **Monitoring**: Cloud Monitoring dashboards and alerts on request rate, 5xx, p50/p95/p99
  per intent, validator retry and strip rates (a hallucination early warning), confirmation
  accept rate, and Gemini token spend.
- Structured JSON logs; sampled transcripts (PII-scrubbed) feed new eval cases.

**Latency budgets** (p95, per turn)

| Stage | Budget | Notes |
|---|---|---|
| Router LLM call | 600 ms | small, structured-output call. Could be replaced by a fine-tuned classifier at ~10 ms |
| Retrieval (search + FAISS + details) | 50 ms | in-process today; ~100 ms with Vector Search |
| Compose LLM call | 2.5 s | stream tokens to the client so time-to-first-token is ~700 ms |
| Grounding validator | 5 ms | regex; a retry adds another compose call, so keep retry rate under 5% |
| Checkpointer read/write | 30 ms | Cloud SQL in-region |
| **Total** | **≈ 3.2 s** (≈ 5.7 s with a validator retry) | cold start excluded; min-instances ≥ 1 in prod |

**Security and cost**
- Authenticated endpoint (IAP or Firebase Auth) and per-user rate limits. Thread ids are bound
  to the user so one user can't resume another's interrupt.
- Prompt-injection hardening: review text is untrusted, so delimit it and never let it change
  routing or tool arguments.
- Budget alerts on both GCP and Gemini API usage.
