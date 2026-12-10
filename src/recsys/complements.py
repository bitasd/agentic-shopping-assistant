"""Complements: item-item co-occurrence with lift.

    lift(i, j) = P(i, j) / (P(i) * P(j)) = C[i, j] * N / (c_i * c_j)

lift > 1 means i and j co-occur more than chance. Lift alone over-rewards rare items
(one shared cart between two rare items => huge lift), so we require a minimum
co-occurrence count (`min_support`) before trusting a pair.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from recsys.catalog import Catalog, Rec


def cooccurrence(carts: pd.DataFrame, catalog: Catalog) -> tuple[np.ndarray, np.ndarray, int]:
    """Returns (C: n x n pair counts with zero diagonal, item_counts: n, n_carts)."""
    n = len(catalog)
    carts = carts[carts["product_id"].isin(catalog.index_of)]
    rows = carts["cart_id"].astype("category").cat.codes.to_numpy()
    cols = carts["product_id"].map(catalog.index_of).to_numpy()
    n_carts = int(rows.max()) + 1
    basket = np.zeros((n_carts, n), dtype=np.float32)  # 3k x 300 dense is ~3.6MB: fine
    basket[rows, cols] = 1.0
    C = (basket.T @ basket).astype(np.int32)
    item_counts = np.diag(C).copy()
    np.fill_diagonal(C, 0)
    return C, item_counts, n_carts


def lift_matrix(C: np.ndarray, item_counts: np.ndarray, n_carts: int,
                min_support: int = 3) -> np.ndarray:
    denom = np.outer(item_counts, item_counts).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = np.where(denom > 0, C * n_carts / denom, 0.0)
    lift[C < min_support] = 0.0
    return lift.astype(np.float32)


class ComplementRecommender:
    """Item-level lift, with a product-type-level backoff for sparse items.

    Expensive items (e.g. a $1,400 lens) appear in few carts, so their item-item pairs
    rarely reach `min_support`. When item-level candidates run out we back off to lift
    between *product types* (aggregated from the same counts) and pick the best-rated
    in-stock item of that type. Results carry `source` so the agent can explain them.
    """

    def __init__(self, catalog: Catalog, lift: np.ndarray, C: np.ndarray, counts: np.ndarray,
                 n_carts: int):
        self.catalog = catalog
        self.lift = lift
        types = sorted({p.product_type for p in catalog.products.values()})
        self.type_of = np.array([types.index(catalog.products[i].product_type)
                                 for i in catalog.ids])
        M = np.zeros((len(catalog), len(types)), dtype=np.float64)  # item -> type one-hot
        M[np.arange(len(catalog)), self.type_of] = 1.0
        # Approximation: a cart with two items of one type counts twice. Rare in our data.
        tC, tcounts = M.T @ C @ M, counts @ M
        with np.errstate(divide="ignore", invalid="ignore"):
            self.type_lift = np.nan_to_num(tC * n_carts / np.outer(tcounts, tcounts))
        np.fill_diagonal(self.type_lift, 0.0)
        self.types = types

    @classmethod
    def load(cls, catalog: Catalog, artifacts: Path | str = "artifacts") -> ComplementRecommender:
        z = np.load(Path(artifacts) / "cooc.npz")
        return cls(catalog, z["lift"], z["C"], z["counts"], int(z["n_carts"]))

    def for_cart(self, cart_ids: list[str], k: int = 3) -> list[Rec]:
        """Top-k in-stock items complementing the cart, at most one per product type.

        Score(j) = sum over cart items i of lift(i, j). Excludes items already in the cart
        and items whose product type is already in the cart (no 2nd espresso machine).
        """
        idx = [self.catalog.index_of[c] for c in cart_ids if c in self.catalog.index_of]
        if not idx:
            return []
        taken_types = {int(self.type_of[i]) for i in idx}
        out: list[Rec] = []

        scores = self.lift[idx].sum(axis=0)
        for j in np.argsort(-scores, kind="stable"):
            if scores[j] <= 0 or len(out) == k:
                break
            p = self.catalog.products[self.catalog.ids[j]]
            if not p.in_stock or int(self.type_of[j]) in taken_types:
                continue
            out.append(Rec(p, float(scores[j]), "item_cooccurrence"))
            taken_types.add(int(self.type_of[j]))

        if len(out) < k:  # backoff: type-level lift, best-rated in-stock item per type
            cart_type_idx = sorted({int(self.type_of[i]) for i in idx})
            tscores = self.type_lift[cart_type_idx].sum(axis=0)
            for t in np.argsort(-tscores, kind="stable"):
                if tscores[t] <= 1.0 or len(out) == k:  # lift <= 1: no real association
                    break
                if int(t) in taken_types:
                    continue
                cands = [self.catalog.products[self.catalog.ids[j]]
                         for j in np.flatnonzero(self.type_of == t)]
                cands = [p for p in cands if p.in_stock]
                if cands:
                    best = max(cands, key=lambda p: (p.rating, -p.price))
                    out.append(Rec(best, float(tscores[t]), "type_cooccurrence"))
                    taken_types.add(int(t))
        return out
