"""Substitutes: nearest neighbours in sentence-embedding space (FAISS, inner product on
L2-normalised vectors == cosine similarity)."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np

from recsys.catalog import Catalog, Product, Rec


def product_text(p: Product) -> str:
    """Text that gets embedded. Attributes are included so e.g. noise-cancelling headphones
    sit closer to other noise-cancelling headphones."""
    attrs = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in p.attributes.items())
    return f"{p.product_type}. {p.title}. Brand {p.brand}. Category {p.category}. {attrs}"


def build_index(embeddings: np.ndarray) -> faiss.Index:
    emb = np.ascontiguousarray(embeddings.astype("float32"))
    faiss.normalize_L2(emb)
    index = faiss.IndexFlatIP(emb.shape[1])  # exact search; 300 items needs nothing fancier
    index.add(emb)
    return index


class SubstituteRecommender:
    def __init__(self, catalog: Catalog, index: faiss.Index):
        if index.ntotal != len(catalog):
            raise ValueError(f"index has {index.ntotal} vectors, catalog has {len(catalog)}")
        self.catalog = catalog
        self.index = index

    @classmethod
    def load(cls, catalog: Catalog, artifacts: Path | str = "artifacts") -> SubstituteRecommender:
        return cls(catalog, faiss.read_index(str(Path(artifacts) / "faiss.index")))

    def similar(self, product_id: str, k: int = 3, same_category: bool = True,
                max_price: float | None = None) -> list[Rec]:
        """Top-k in-stock items most similar to `product_id`, excluding itself."""
        anchor = self.catalog.get(product_id)
        if anchor is None:
            raise KeyError(product_id)
        vec = self.index.reconstruct(self.catalog.index_of[product_id]).reshape(1, -1)
        # Over-fetch, then filter (stock, category, price). Cheap at this scale.
        scores, idx = self.index.search(vec, min(len(self.catalog), k * 10 + 1))
        out = []
        for score, i in zip(scores[0], idx[0], strict=True):
            p = self.catalog.products[self.catalog.ids[i]]
            if p.id == product_id or not p.in_stock:
                continue
            if same_category and p.category != anchor.category:
                continue
            if max_price is not None and p.price > max_price:
                continue
            out.append(Rec(p, float(score), "embedding_similarity"))
            if len(out) == k:
                break
        return out
