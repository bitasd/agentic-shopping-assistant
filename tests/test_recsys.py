import numpy as np
import pandas as pd

from recsys import data
from recsys.catalog import Catalog
from recsys.complements import ComplementRecommender, cooccurrence, lift_matrix
from recsys.substitutes import SubstituteRecommender
from tests.conftest import needs_artifacts

# ---------- data ----------


def test_generation_is_deterministic(tmp_path):
    a_cat, a_carts = data.main(tmp_path / "a", seed=7)
    b_cat, b_carts = data.main(tmp_path / "b", seed=7)
    pd.testing.assert_frame_equal(a_cat, b_cat)
    pd.testing.assert_frame_equal(a_carts, b_carts)


def test_catalog_schema(catalog):
    df = catalog.df
    assert len(df) == 300 and df["id"].is_unique
    assert df["category"].nunique() == 5
    assert df["reviews"].map(len).between(2, 3).all()
    assert (df["price"] > 0).all() and df["rating"].between(1, 5).all()
    assert 0.7 < df["in_stock"].mean() < 0.95


# ---------- search ----------


def test_search_prefers_head_noun(catalog):
    assert catalog.search("headphones", 1)[0].product_type == "over-ear headphones"
    assert catalog.search("headphone case", 1)[0].product_type == "headphone case"


def test_search_exact_id_and_price_filter(catalog):
    assert [p.id for p in catalog.search("tell me about P0042")] == ["P0042"]
    assert all(p.price <= 300 for p in catalog.search("espresso machine", 5, max_price=300))


# ---------- complements ----------


def test_lift_hand_computed():
    # 4 carts: {A,B}, {A,B}, {A,C}, {D}.  lift(A,B) = 2*4 / (3*2) = 1.333
    cat = Catalog(pd.DataFrame({
        "id": list("ABCD"), "title": list("ABCD"), "category": ["x"] * 4,
        "product_type": list("abcd"), "brand": ["b"] * 4, "price": [1.0] * 4,
        "rating": [4.0] * 4, "attributes": ["{}"] * 4, "reviews": [[]] * 4, "in_stock": [True] * 4,
    }))
    carts = pd.DataFrame({"cart_id": ["1", "1", "2", "2", "3", "3", "4"],
                          "product_id": ["A", "B", "A", "B", "A", "C", "D"]})
    C, counts, n = cooccurrence(carts, cat)
    assert n == 4 and counts.tolist() == [3, 2, 1, 1] and C[0, 1] == 2
    lift = lift_matrix(C, counts, n, min_support=1)
    assert np.isclose(lift[0, 1], 2 * 4 / (3 * 2))
    assert lift_matrix(C, counts, n, min_support=3)[0, 1] == 0  # below support -> dropped


@needs_artifacts
def test_complements_constraints(catalog):
    rec = ComplementRecommender.load(catalog)
    cart = [catalog.search("espresso machine", 1)[0].id]
    out = rec.for_cart(cart, k=4)
    types = [r.product.product_type for r in out]
    assert len(out) == 4
    assert len(set(types)) == len(types), "at most one item per product type"
    assert "espresso machine" not in types
    assert all(r.product.in_stock and r.product.id not in cart for r in out)
    assert rec.for_cart(["NOPE"]) == []


@needs_artifacts
def test_complements_recover_planted_patterns(catalog):
    """Offline quality check: for every anchor item, most top-3 complements should be of a
    product type we planted as its accessory in the generator."""
    rec = ComplementRecommender.load(catalog)
    hits = total = 0
    for anchor_type, accs in data.COMPLEMENTS.items():
        planted = {t for t, _ in accs} | {t for t, _ in data.CROSS_LINKS.get(anchor_type, [])}
        for p in catalog.products.values():
            if p.product_type != anchor_type:
                continue
            for r in rec.for_cart([p.id], k=3):
                hits += r.product.product_type in planted
                total += 1
    assert total > 0 and hits / total >= 0.85, f"precision {hits / total:.2f}"


# ---------- substitutes ----------


@needs_artifacts
def test_substitutes_constraints(catalog):
    rec = SubstituteRecommender.load(catalog)
    anchor = catalog.search("mirrorless camera", 1)[0]
    out = rec.similar(anchor.id, k=3, max_price=anchor.price * 1.2)
    assert len(out) == 3
    assert all(r.product.id != anchor.id and r.product.in_stock for r in out)
    assert all(r.product.category == anchor.category for r in out)
    assert all(r.product.price <= anchor.price * 1.2 for r in out)
    assert [r.score for r in out] == sorted([r.score for r in out], reverse=True)


@needs_artifacts
def test_substitutes_mostly_same_type(catalog):
    """Offline quality check: embedding neighbours should share the anchor's product type."""
    rec = SubstituteRecommender.load(catalog)
    same = total = 0
    for p in catalog.products.values():
        for r in rec.similar(p.id, k=3):
            same += r.product.product_type == p.product_type
            total += 1
    assert same / total >= 0.9, f"same-type precision {same / total:.2f}"
