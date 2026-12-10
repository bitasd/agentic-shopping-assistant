from agent import grounding

EVIDENCE = {
    "P0001": {"id": "P0001", "price": 99.99},
    "P0002": {"id": "P0002", "price": 1249.50},
}


def test_grounded_text_passes():
    text = "| A (P0001) | $99.99 |\n| B (P0002) | $1,249.50 |\nCheapest is $99.99."
    assert grounding.check(text, EVIDENCE).ok


def test_unknown_id_flagged():
    r = grounding.check("Try P0001 or P0777.", EVIDENCE)
    assert not r.ok and r.unknown_ids == ["P0777"] and r.bad_lines == [0]


def test_invented_price_flagged():
    r = grounding.check("Only $42.00 today!", EVIDENCE)
    assert not r.ok and r.unknown_prices == ["$42.00"]


def test_misattributed_price_flagged():
    # $1,249.50 is a real price, but not P0001's
    r = grounding.check("P0001 costs $1,249.50", EVIDENCE)
    assert not r.ok and r.unknown_prices == ["$1,249.50"]


def test_derived_total_allowed():
    text = "Bundle total: $1349.49"
    assert not grounding.check(text, EVIDENCE).ok
    assert grounding.check(text, EVIDENCE, derived_prices=[1349.49]).ok


def test_strip_removes_only_bad_lines():
    text = "good P0001 $99.99\nbad P0999\nfine"
    r = grounding.check(text, EVIDENCE)
    out = grounding.strip(text, r)
    assert "P0999" not in out and "good P0001" in out and "fine" in out
    assert grounding.STRIP_NOTE in out
    assert grounding.check(out, EVIDENCE).ok


def test_user_stated_budget_is_grounded():
    text = "Here are options under your $200 budget: P0001 at $99.99."
    assert not grounding.check(text, EVIDENCE).ok
    user = "compare headphones under $200"
    assert grounding.check(text, EVIDENCE, grounding.prices_in(user)).ok
