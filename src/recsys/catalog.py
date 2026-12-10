"""In-memory catalog: id lookup + a tiny keyword search used to resolve user mentions.

Keyword search (not embeddings) keeps the serving image free of torch: the encoder is only
needed offline to build item vectors. Trade-off: free-text queries like "something to keep
my drinks cold" won't resolve well. See README "What I'd do in production".
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "for", "my", "me", "and", "or", "to", "of", "with", "some", "i",
         "can", "you", "please", "it", "is", "this", "that", "what", "which", "in", "on"}


def tokenize(text: str) -> list[str]:
    toks = [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]
    # crude singularization so "headphones" matches "headphone case" and vice versa
    return [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t
            for t in toks]


@dataclass(frozen=True)
class Product:
    id: str
    title: str
    category: str
    product_type: str
    brand: str
    price: float
    rating: float
    attributes: dict
    reviews: list[str]
    in_stock: bool

    def summary(self) -> dict:
        """Compact view handed to tools/LLM (no reviews)."""
        return {"id": self.id, "title": self.title, "product_type": self.product_type,
                "brand": self.brand, "price": self.price, "rating": self.rating,
                "in_stock": self.in_stock}

    def details(self) -> dict:
        return {**self.summary(), "attributes": self.attributes, "reviews": self.reviews}


@dataclass(frozen=True)
class Rec:
    """A recommendation: product + score + where the score came from (for explanations)."""

    product: Product
    score: float
    source: str


class Catalog:
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        self.products: dict[str, Product] = {}
        for row in self.df.itertuples(index=False):
            self.products[row.id] = Product(
                id=row.id, title=row.title, category=row.category,
                product_type=row.product_type, brand=row.brand, price=float(row.price),
                rating=float(row.rating), attributes=json.loads(row.attributes),
                reviews=list(row.reviews), in_stock=bool(row.in_stock))
        self.ids: list[str] = self.df["id"].tolist()
        self.index_of = {pid: i for i, pid in enumerate(self.ids)}
        self._tokens = {}
        for p in self.products.values():
            ptype = tokenize(p.product_type)
            # boolean attributes that are True become searchable ("noise cancelling")
            attr = {t for k, v in p.attributes.items() if v is True for t in tokenize(k)}
            self._tokens[p.id] = {"type": set(ptype), "head": ptype[-1] if ptype else "",
                                  "brand": set(tokenize(p.brand)), "title": set(tokenize(p.title)),
                                  "cat": set(tokenize(p.category)), "attr": attr}

    @classmethod
    def load(cls, path: Path | str = "data/catalog.parquet") -> Catalog:
        return cls(pd.read_parquet(path))

    def get(self, pid: str) -> Product | None:
        return self.products.get(pid)

    def __len__(self) -> int:
        return len(self.products)

    def search(self, query: str, k: int = 5, max_price: float | None = None,
               in_stock_only: bool = False) -> list[Product]:
        """Score = weighted token overlap. The product type's head noun matters most
        ("headphone case" is a *case*), then other type tokens, brand, title, attributes."""
        # Exact id mentions win outright.
        ids = [p for p in re.findall(r"\bP\d{4}\b", query.upper()) if p in self.products]
        if ids:
            return [self.products[i] for i in ids][:k]
        q = set(tokenize(query))
        if not q:
            return []
        scored = []
        for pid, t in self._tokens.items():
            p = self.products[pid]
            if max_price is not None and p.price > max_price:
                continue
            if in_stock_only and not p.in_stock:
                continue
            title_only = t["title"] - t["type"] - t["brand"]  # adjective/model tokens
            score = (3.0 * (t["head"] in q) + 1.5 * len(q & t["type"])
                     + 2.0 * len(q & t["brand"]) + 1.0 * len(q & title_only)
                     + 0.5 * len(q & t["cat"]) + 0.5 * len(q & t["attr"]))
            if score > 0:
                # tie-break by rating so the "best" match surfaces first
                scored.append((score, p.rating, pid))
        scored.sort(reverse=True)
        return [self.products[pid] for _, _, pid in scored[:k]]
