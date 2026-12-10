"""Offline evaluation of the complement recommender (no LLM involved).

Question: if a shopper already has some items, does `ComplementRecommender` suggest the item
they actually bought with them?

Method (leave-one-out on held-out carts):
1. Split carts 80/20 by cart id. Fit co-occurrence + lift on the 80% only, so the test carts
   were never seen (otherwise we'd be scoring memorisation).
2. For each held-out cart with >= 2 items, hide each item in turn and ask for k
   recommendations given the remaining items.
3. Score with
   - hit_rate@k:      share of cases where the exact hidden item is in the top k
   - type_hit_rate@k: share where an item of the hidden item's product type is in the top k
                      (the recommender returns one item per type, so this is the fairer view
                      of "did it suggest the right kind of thing")
   - mrr@k:           mean reciprocal rank of the exact item (1 if first, 1/2 if second, ...)
4. Compare with two baselines that any real model must beat:
   - popularity: the k most-bought items not already in the cart
   - random:     k random items not in the cart (seeded)

Usage:  uv run python -m evals.recsys_offline [--k 5]
Writes evals/reports/recsys-offline.json; exits 1 if the model doesn't beat popularity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.catalog import Catalog
from recsys.complements import ComplementRecommender, cooccurrence, lift_matrix

MIN_SUPPORT = 3  # same as recsys.build
SEED = 0


def split_carts(carts: pd.DataFrame, test_frac: float = 0.2, seed: int = SEED):
    ids = carts["cart_id"].unique()
    rng = np.random.default_rng(seed)
    test_ids = set(rng.choice(ids, size=int(len(ids) * test_frac), replace=False))
    is_test = carts["cart_id"].isin(test_ids)
    return carts[~is_test], carts[is_test]


def leave_one_out(test: pd.DataFrame) -> list[tuple[list[str], str]]:
    """(context items, hidden item) pairs from every held-out cart with >= 2 items."""
    cases = []
    for _, items in test.groupby("cart_id")["product_id"]:
        items = list(dict.fromkeys(items))  # dedupe, keep order
        if len(items) < 2:
            continue
        for i, hidden in enumerate(items):
            cases.append((items[:i] + items[i + 1:], hidden))
    return cases


def score(cases, recommend, catalog: Catalog, k: int) -> dict:
    hits = type_hits = rr = 0.0
    for context, hidden in cases:
        recs = recommend(context)[:k]
        hidden_type = catalog.products[hidden].product_type
        if hidden in recs:
            hits += 1
            rr += 1.0 / (recs.index(hidden) + 1)
        if any(catalog.products[r].product_type == hidden_type for r in recs):
            type_hits += 1
    n = len(cases)
    return {f"hit_rate@{k}": hits / n, f"type_hit_rate@{k}": type_hits / n, f"mrr@{k}": rr / n}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    args = ap.parse_args(argv)
    k = args.k

    catalog = Catalog.load(args.data_dir / "catalog.parquet")
    carts = pd.read_parquet(args.data_dir / "carts.parquet")
    train, test = split_carts(carts)

    C, counts, n_carts = cooccurrence(train, catalog)
    model = ComplementRecommender(catalog, lift_matrix(C, counts, n_carts, MIN_SUPPORT),
                                  C, counts, n_carts)
    popular = [catalog.ids[i] for i in np.argsort(-counts, kind="stable")]
    rng = np.random.default_rng(SEED)

    def model_recs(ctx):
        return [r.product.id for r in model.for_cart(ctx, k=k)]

    def popularity_recs(ctx):
        return [p for p in popular if p not in ctx][:k]

    def random_recs(ctx):
        pool = [p for p in catalog.ids if p not in ctx]
        return list(rng.choice(pool, size=k, replace=False))

    cases = leave_one_out(test)
    results = {name: score(cases, fn, catalog, k) for name, fn in
               [("complements (lift)", model_recs), ("popularity", popularity_recs),
                ("random", random_recs)]}

    print(f"Offline complement eval | train carts {train.cart_id.nunique()} | "
          f"test carts {test.cart_id.nunique()} | {len(cases)} leave-one-out cases | k={k}\n")
    cols = list(next(iter(results.values())))
    print(f"{'recommender':22}" + "".join(f"{c:>18}" for c in cols))
    for name, m in results.items():
        print(f"{name:22}" + "".join(f"{m[c]:>17.1%} " if "rate" in c else f"{m[c]:>17.3f} "
                                     for c in cols))

    ok = all(results["complements (lift)"][c] > results["popularity"][c] for c in cols)
    print(f"\nGATE (beats popularity on every metric): {'passed' if ok else 'FAILED'}")

    out = Path("evals/reports/recsys-offline.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"k": k, "n_cases": len(cases), "results": results,
                               "gate_passed": ok}, indent=2))
    print(f"report: {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
