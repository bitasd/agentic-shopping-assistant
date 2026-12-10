"""Tools the agent calls. Thin, JSON-in/JSON-out wrappers around the recommender.

Every call is recorded (name + args) so evals can check the trajectory, and every product a
tool returns is added to `evidence`, the only source of truth the grounding validator
accepts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from recsys.catalog import Catalog
from recsys.complements import ComplementRecommender
from recsys.substitutes import SubstituteRecommender


@dataclass
class ToolRun:
    """Collects trace + evidence for a single turn."""

    trace: list[dict] = field(default_factory=list)
    evidence: dict[str, dict] = field(default_factory=dict)
    derived_prices: list[float] = field(default_factory=list)

    def record(self, tool: str, args: dict, products: list[dict]) -> None:
        self.trace.append({"tool": tool, "args": args})
        for p in products:
            self.evidence[p["id"]] = {**self.evidence.get(p["id"], {}), **p}


class Toolbox:
    def __init__(self, catalog: Catalog, subs: SubstituteRecommender,
                 comps: ComplementRecommender):
        self.catalog = catalog
        self.subs = subs
        self.comps = comps

    @classmethod
    def load(cls, data_dir: Path | str = "data", artifacts: Path | str = "artifacts") -> Toolbox:
        catalog = Catalog.load(Path(data_dir) / "catalog.parquet")
        return cls(catalog, SubstituteRecommender.load(catalog, artifacts),
                   ComplementRecommender.load(catalog, artifacts))

    # Each tool takes a ToolRun first so it can record itself.

    def search_catalog(self, run: ToolRun, query: str, k: int = 3,
                       max_price: float | None = None, in_stock_only: bool = False) -> list[dict]:
        out = [p.summary() for p in self.catalog.search(query, k, max_price=max_price,
                                                         in_stock_only=in_stock_only)]
        run.record("search_catalog", {"query": query, "k": k, "max_price": max_price,
                                      "in_stock_only": in_stock_only}, out)
        return out

    def get_substitutes(self, run: ToolRun, product_id: str, k: int = 3,
                        max_price: float | None = None) -> list[dict]:
        out = [{**r.product.summary(), "similarity": round(r.score, 3)}
               for r in self.subs.similar(product_id, k=k, max_price=max_price)]
        run.record("get_substitutes", {"product_id": product_id, "k": k,
                                       "max_price": max_price}, out)
        return out

    def get_product_details(self, run: ToolRun, product_ids: list[str]) -> list[dict]:
        out = [p.details() for pid in product_ids if (p := self.catalog.get(pid))]
        run.record("get_product_details", {"product_ids": product_ids}, out)
        return out

    def get_complements(self, run: ToolRun, cart_ids: list[str], k: int = 3) -> dict:
        recs = self.comps.for_cart(cart_ids, k=k)
        items = [{**r.product.summary(), "score": round(r.score, 2), "source": r.source}
                 for r in recs]
        total = round(sum(i["price"] for i in items), 2)
        run.record("get_complements", {"cart_ids": cart_ids, "k": k}, items)
        if items:
            run.derived_prices.append(total)
        return {"items": items, "bundle_total": total}

    def update_cart(self, run: ToolRun, cart: dict[str, int], changes: list[dict]) -> dict:
        """Mock cart update: pure function returning the new cart (no external system)."""
        new = dict(cart)
        for c in changes:
            new[c["id"]] = new.get(c["id"], 0) + int(c["qty"])
        lines = [{**self.catalog.products[pid].summary(), "qty": q} for pid, q in new.items()]
        total = round(sum(line["price"] * line["qty"] for line in lines), 2)
        run.record("update_cart", {"changes": [{"id": c["id"], "qty": c["qty"]}
                                               for c in changes]}, lines)
        run.derived_prices.append(total)
        return {"cart": new, "lines": lines, "total": total}
