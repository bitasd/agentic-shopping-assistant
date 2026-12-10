# Evals

An offline eval suite for the shopping agent. It answers three questions on every change:

1. **Does the agent understand the request?** (intent accuracy)
2. **Does it take the right steps?** (trajectory accuracy)
3. **Is what it says true and useful?** (groundedness, LLM-as-judge), **and how fast is it?** (latency)

```bash
uv run python -m evals.run --mode fake               # offline + deterministic: what CI runs
uv run python -m evals.run --mode gemini             # real model, real judge (needs GOOGLE_API_KEY)
uv run python -m evals.run --mode fake --only cmp-01 add-07 -v   # debug a few cases, print answers
```

The command prints a per-case table and a metric table broken down by intent and difficulty.
It also writes `evals/reports/report-<mode>.json` (every case's input, trace, tool args,
response and judge rationale), and **exits 1 if any gate in `thresholds.yaml` fails**.

## Files

| File | What it is |
|---|---|
| `cases.yaml` | 30 labeled cases (11 compare, 10 complete, 9 add_to_cart), 9 tagged `hard` |
| `metrics.py` | Metric definitions: one small pure function each |
| `judge.py` | Helpfulness rubric + Gemini judge + offline heuristic judge |
| `thresholds.yaml` | CI gates, separate for `fake` and `gemini` modes |
| `run.py` | Runner: executes cases, judges, aggregates, gates |
| `recsys_offline.py` | Offline recommender eval: held-out carts vs popularity/random baselines (no LLM) |

## The cases

Each case has an `input`, `expected_intent`, the exact `expected_tools` sequence, and a
`reference` describing what a good answer does (given to the judge). Cases can also seed
state:

- `setup_cart`: pre-fills the cart, for "what else do I need with my cart?" cases.
- `setup_turns`: earlier messages in the same thread. This tests memory, e.g. "add the
  first one" after a comparison.
- `confirm: approve | reject`: how the simulated human answers the confirmation interrupt.
  Rejections are tested too: a rejected add must leave the cart unchanged and must not
  call `update_cart`.

**Difficulty.** About a third of the cases are `hard`. They are paraphrases without obvious
keywords ("help me choose a burr grinder") or contain *misleading* keywords ("what should I
**buy** along with a console?" is a complete request, not an add). They're reported as a
separate column so a model upgrade (or regression) on hard cases isn't averaged away.

**Adding a case.** Product ids are stable because data generation is seeded. Pick ids with
`uv run python -c "from recsys.catalog import Catalog; ..."`, write the case, then run it
alone with `--only <id> -v`.

---

## Metrics

### 1. Intent accuracy

`intent == expected_intent`, averaged over cases.

- **Catches:** router regressions such as prompt changes, model swaps, or new intents that steal
  traffic from old ones. Because routing decides everything downstream, this is the first
  number to look at when other metrics drop.
- **Limitations:** it's exact-match on a label, so all errors count the same. Routing a
  compare request to `clarify` (harmless: the user rephrases) costs as much as routing it to
  `add_to_cart` (bad: it proposes a purchase). Accuracy also hides class imbalance. Read the
  per-intent columns, or add a confusion matrix if the intent set grows. With 30 cases, one
  case is 3.3 points, so differences of a few points are noise.

### 2. Trajectory accuracy

Exact match between the ordered list of tools the agent called this turn and
`expected_tools`, e.g. `[search_catalog, get_substitutes, get_product_details]`.

It's reported two ways:
- **end-to-end** (`trajectory_accuracy`): misroutes count as misses.
- **given correct intent** (`trajectory_accuracy_given_intent`): only cases the router got
  right. This separates *router* errors from *pipeline* errors. If this number drops while
  intent accuracy holds, something in graph wiring or tool logic broke.

- **Catches:** skipped steps (comparing without fetching details, so the answer must
  invent attributes), extra steps (a pointless search when the cart already says what to
  complement), state bugs (a rejected confirmation that still calls `update_cart`), and
  memory bugs ("add the first one" resolving to the wrong product).
- **Limitations:**
  - Exact sequence matching is strict. When several trajectories are valid it penalises
    harmless variation; a set- or subsequence-based match would be more forgiving. That's fine
    here because each intent has one deterministic tool sequence. With a free tool-calling
    agent, you'd want something more lenient.
  - It only checks tool **names**, not **arguments**. Searching for the wrong product passes.
    Arguments are in the JSON report (`tool_calls`) for debugging, and per-case argument
    assertions (e.g. `max_price == 200`) would be the next addition.
  - A correct trajectory doesn't mean a correct answer. That's what the next two metrics are for.

### 3. Groundedness rate (and first-draft groundedness)

A final answer is *grounded* if every product id (`P####`) it mentions was returned by a
tool this turn, and every dollar amount equals a returned price, a tool-computed total, or
an amount the user wrote ("under $200"). If a line names specific products, its prices must
belong to *those* products. That catches the classic "real price, wrong product" error.

The runner re-checks every final answer **independently** of the in-graph validator, so a
bug that bypasses the validator (e.g. a new node that writes responses without going
through `validate`) still shows up. This happened during development: a canned help message
containing "$200" failed the check and exposed that budget echoes were being treated as
hallucinated prices.

Two companion numbers:
- `first_draft_groundedness`: the share of LLM-written answers that passed on the **first**
  draft. This measures how much the *model* hallucinates. The gap between this and
  `groundedness_rate` is what the validator's re-prompt and strip step is buying you.
- `validator_strip_rate`: the share where the retry also failed and lines were removed.
  A rising strip rate means users see truncated answers, even though "groundedness" still reads 100%.

- **Catches:** invented products, invented or stale prices, prices attached to the wrong
  item, and arithmetic the model did itself instead of using tool totals.
- **Limitations:** it's a *lexical* check on ids and dollar amounts only.
  - It can't see wrong **attributes** ("this one has noise cancelling" when it doesn't),
    wrong **titles** mentioned without an id, or invented **review quotes**.
  - It can't catch claims that are true of a product but irrelevant or misleading.
  - Prices written in another format ("199 dollars", "€180") aren't detected at all.
  - Closing those gaps needs either structured output (the model returns ids and the
    template renders facts) or an NLI or LLM-based claim checker per sentence, at extra
    latency and cost.

### 4. LLM-as-judge helpfulness

A judge scores each answer 1–5 on four criteria, and the score is their mean. `judge_pass_rate`
is the share of answers scoring 4 or more.

| Criterion | Question the judge answers |
|---|---|
| relevance | Does it address what was asked: right intent, right product type, budget/quantity respected? |
| specificity | Does it use concrete tool data (names, ids, prices, attributes, review evidence) rather than generic advice? |
| actionability | Is there a clear next step: a recommendation, a bundle to add, an explicit cart outcome? |
| clarity | Is it organised and concise (table for comparisons, list for bundles, no filler)? |

Scale: 5 excellent · 4 good, minor gaps · 3 acceptable, clearly improvable · 2 weak · 1 unhelpful/wrong.
The judge sees the request, the case's `reference` ("what a good answer does"), the tool
data, and the answer. It returns per-criterion scores **and a rationale**. The rationale
matters more than the number when debugging, and it's printed for any case scoring below 4.

**Two judges:**
- `GeminiJudge` (`--judge gemini`, the default with `--mode gemini`): the real measurement.
- `HeuristicJudge` (default in fake mode/CI): deterministic rules for the *observable*
  parts of the rubric. Examples: misrouted (−3 relevance), cites products over the budget (−2),
  compare without a table (−2 clarity), no recommendation (−2 actionability). It is a
  **smoke test**: it catches format and structure regressions offline, but it can't tell good
  prose from bad. Never quote mock-mode judge scores as quality.

- **Catches:** answers that are grounded and well-routed but still unhelpful. Examples:
  ignoring the budget, no recommendation, a wall of text, or a bundle with no reasons.
- **Limitations:**
  - LLM judges are biased toward **longer** and **more confident** answers, and toward
    their own model family's style. Here Gemini judges Gemini, so the same model family
    grades itself.
  - Scores drift with judge model versions. Pin `JUDGE_MODEL` and re-baseline when you change it.
  - The judge isn't **calibrated** against humans yet. The fix is to label ~50 answers
    by hand and report judge–human agreement (e.g. Cohen's κ or Spearman ρ) before trusting
    small score differences.
  - Score variance: even at temperature 0, scores can move by about ±0.25 between runs. Don't
    gate on deltas smaller than that.

### 5. Latency p50 / p95

Wall-clock time per case, **nearest-rank** percentiles. For add_to_cart cases this is both
graph runs (propose → interrupt, then resume → apply), excluding simulated "human time".

- **Catches:** extra LLM calls (e.g. the validator retry firing too often shows up as a p95
  jump before it shows up anywhere else), slow tools, and accidental N+1 lookups.
- **Limitations:**
  - With 30 samples, p95 is the 2nd-slowest case, so one slow call moves it. Use `--only` to
    repeat suspicious cases, or run the suite several times for stable numbers.
  - Offline latency ≠ production latency: no cold starts, network hops, or concurrent
    load. In fake mode it's pure graph overhead (single-digit ms), which is useful for
    catching code regressions but says nothing about user experience. Production latency
    belongs in tracing (see the main README).
  - Gemini latency depends on region, quota, and time of day. That's why its gate is loose.

### 6. Recommender quality (offline, no LLM)

The agent metrics above treat the recommender as a given. This one checks the recommender
itself: **when a shopper already has some items, does it suggest what they actually bought
with them?** Run it with `make eval-recsys`.

**Method (leave-one-out on held-out carts):** split carts 80/20, fit co-occurrence + lift on
the 80% only, then for every held-out cart hide each item in turn and recommend k items from
the rest.

- **hit_rate@k**: the exact hidden item is in the top k.
- **type_hit_rate@k**: an item of the hidden item's *type* is in the top k (the recommender
  returns one item per type, so this is the fairer "right kind of thing" view).
- **mrr@k**: mean reciprocal rank of the exact item (1 if first, ½ if second, …).

Every number is compared with two baselines: **popularity** (best-sellers not in the cart)
and **random**. The gate fails if lift doesn't beat popularity on every metric.

| k = 5, 1,448 cases | hit rate | type hit rate | MRR |
|---|---|---|---|
| **complements (lift)** | **15.0%** | **87.4%** | **0.109** |
| popularity | 8.1% | 26.2% | 0.034 |
| random | 1.2% | 17.7% | 0.005 |

- **Catches:** broken co-occurrence/lift code, a bad `min_support`, the backoff drowning out
  real signal, and data leaks (fitting on test carts would inflate these numbers).
- **Limitations:**
  - The carts are synthetic with planted patterns, so this measures "recovers the planted
    structure", not real shopper behaviour.
  - Exact-item hit rate is capped by design: the recommender filters out-of-stock items and
    returns one item per type, while the hidden item may be any of ~12 in its type.
  - Offline accuracy is not business impact. In production the deciding test is an online
    A/B test on add-to-cart rate and revenue per session.

---

## Results

Mock mode (`--mode fake`, heuristic judge), 30 cases:

| metric | all | compare | complete | add_to_cart | hard |
|---|---|---|---|---|---|
| intent accuracy | 76.7% | 63.6% | 80.0% | 88.9% | 33.3% |
| trajectory accuracy | 70.0% | 63.6% | 60.0% | 88.9% | 11.1% |
| trajectory acc. given intent | 91.3% | 100% | 75.0% | 100% | 33.3% |
| groundedness | 100% | 100% | 100% | 100% | 100% |
| judge mean (heuristic) | 4.42 | 4.00 | 4.72 | 4.61 | 3.53 |
| latency p50 / p95 | 1.6 / 3.9 ms | | | | |

**How to read this:** the keyword router gets easy cases right and misses most hard
paraphrases (33% on `hard`). That's the expected baseline for a non-LLM router and the gap a
real model should close. Pipeline correctness is high: 100% trajectory given intent for
compare and add. The complete misses are the fake router extracting non-product phrases
("setup", "photo trip") as a product query, which triggers an unnecessary search.

Gemini mode (`--mode gemini`, `gemini-3.8-flash`, Gemini judge): 100% on intent,
trajectory and groundedness, judge mean 4.97, p95 7.7 s. The first run scored 83% trajectory
accuracy and failed the gate, which exposed two router bugs that are now fixed (see the main
README). Its gates live in `thresholds.yaml` under `gemini:`.

## Using it as a CI gate

`thresholds.yaml` has one block per agent mode. CI runs `--mode fake`, which is offline,
deterministic and free. Its gates sit slightly *below* the current baseline, so they catch
code regressions without demanding perfection from a keyword router. `groundedness_rate` is
gated at 1.0 because the validator must never let an ungrounded answer out in any mode.

When you intentionally change behaviour (new case, better router), re-run, look at the
diff in `report-fake.json`, and move the baseline comment and gates in the same PR.

## What I'd add next

- Argument-level assertions per case (`max_price`, `quantity`, resolved product id).
- A confusion matrix for intents, plus cost-weighted errors (misrouting to `add_to_cart` costs more).
- Judge calibration against ~50 human labels; pairwise A/B judging when comparing two
  prompts or models (more sensitive than absolute 1–5 scores).
- A claim-level faithfulness check for attributes and review quotes.
- Multiple runs per case in Gemini mode, reporting mean ± std, to separate signal from sampling noise.
- Growing the set from production traces: every thumbs-down or failed confirmation becomes
  a candidate eval case.
