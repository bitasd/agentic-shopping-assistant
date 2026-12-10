"""Grounding validator: every product id and price in an answer must come from tool output.

Checks, line by line:
- every `P####` id must be a key of `evidence` (i.e. a tool returned it this turn);
- every `$` amount must match a price in evidence or a tool-computed total (to the cent).
  If the line also names product ids, the price must belong to *one of those products*
  (or be a derived total). This catches the classic misattribution: a real price attached
  to the wrong product.

Limitations (documented in evals/README.md): it only sees ids and dollar amounts. It cannot
catch wrong attributes ("has noise cancelling" when it doesn't), wrong product titles
without ids, or unsupported claims in prose.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

ID_RE = re.compile(r"\bP\d{4}\b")
PRICE_RE = re.compile(r"\$\s?(\d+(?:,\d{3})*(?:\.\d{1,2})?)")


@dataclass
class GroundingReport:
    ok: bool
    unknown_ids: list[str] = field(default_factory=list)
    unknown_prices: list[str] = field(default_factory=list)
    bad_lines: list[int] = field(default_factory=list)

    def feedback(self) -> str:
        parts = []
        if self.unknown_ids:
            parts.append(f"product ids not in the tool results: {', '.join(self.unknown_ids)}")
        if self.unknown_prices:
            parts.append(f"prices not matching the tool results: {', '.join(self.unknown_prices)}")
        return ("Your previous answer referenced " + "; ".join(parts) +
                ". Use ONLY ids and prices that appear in the provided product data.")

    def to_dict(self) -> dict:
        return asdict(self)


def _price(s: str) -> float:
    return round(float(s.replace(",", "")), 2)


def prices_in(text: str) -> list[float]:
    """Dollar amounts in free text, e.g. the user's own budget ("under $200")."""
    return [_price(m) for m in PRICE_RE.findall(text)]


def check(text: str, evidence: dict[str, dict],
          derived_prices: Iterable[float] = ()) -> GroundingReport:
    known_prices = {round(float(p["price"]), 2) for p in evidence.values() if "price" in p}
    derived = {round(float(x), 2) for x in derived_prices}
    report = GroundingReport(ok=True)
    for n, line in enumerate(text.splitlines()):
        ids = ID_RE.findall(line)
        bad = False
        for pid in ids:
            if pid not in evidence:
                report.unknown_ids.append(pid)
                bad = True
        line_prices = {round(float(evidence[i]["price"]), 2) for i in ids if i in evidence}
        allowed = (line_prices or known_prices) | derived
        for raw in PRICE_RE.findall(line):
            if _price(raw) not in allowed:
                report.unknown_prices.append(f"${raw}")
                bad = True
        if bad:
            report.bad_lines.append(n)
    report.ok = not report.bad_lines
    return report


STRIP_NOTE = "_(Some details could not be verified against the catalog and were removed.)_"


def strip(text: str, report: GroundingReport) -> str:
    """Drop every line with an ungrounded id/price. A table row or sentence with one wrong
    fact can't be trusted as a whole, so we remove the line rather than patching tokens."""
    bad = set(report.bad_lines)
    kept = [line for n, line in enumerate(text.splitlines()) if n not in bad]
    return "\n".join(kept).rstrip() + "\n\n" + STRIP_NOTE
