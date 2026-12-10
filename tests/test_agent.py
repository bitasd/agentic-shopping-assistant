import pytest

from agent import grounding
from agent.llm import FakeLLM
from agent.service import Assistant, NoPendingConfirmation
from agent.tools import Toolbox
from tests.conftest import needs_artifacts

pytestmark = needs_artifacts


@pytest.fixture(scope="module")
def toolbox():
    return Toolbox.load()


@pytest.fixture
def bot(toolbox):
    return Assistant(llm=FakeLLM(), tools=toolbox)


def test_compare_trajectory_and_grounding(bot):
    r = bot.chat("t1", "compare noise cancelling headphones under $200")
    assert r["intent"] == "compare"
    assert r["trace"] == ["search_catalog", "get_substitutes", "get_product_details"]
    assert r["grounding"]["ok"]
    assert grounding.check(r["response"], r["evidence"], r["derived_prices"]).ok
    # budget respected for every product in the table
    assert all(p["price"] <= 200 for p in r["evidence"].values())


def test_complete_from_mentioned_product(bot):
    r = bot.chat("t2", "what goes with an espresso machine?")
    assert r["intent"] == "complete"
    assert r["trace"] == ["search_catalog", "get_complements"]
    assert "Bundle total" in r["response"] and r["grounding"]["ok"]



def test_complete_skips_search_for_cart_ids(bot):
    # Gemini sometimes echoes a cart item's id as the search query; that search is redundant.
    bot.set_cart("t2b", {"P0064": 1})
    r = bot.chat("t2b", "what goes with P0064?")
    assert r["intent"] == "complete"
    assert r["trace"] == ["get_complements"]

def test_add_to_cart_interrupt_approve(bot):
    r = bot.chat("t3", "add 2 P0042 to my cart")
    assert r["pending_confirmation"]["type"] == "confirm_cart_changes"
    assert r["pending_confirmation"]["proposal"][0] == {
        "id": "P0042", "title": bot.tools.catalog.get("P0042").title,
        "price": bot.tools.catalog.get("P0042").price, "qty": 2}
    assert r["cart"] == {}  # nothing changes before confirmation
    r = bot.confirm("t3", approved=True)
    assert r["trace"] == ["search_catalog", "update_cart"]
    assert r["cart"] == {"P0042": 2} and r["pending_confirmation"] is None


def test_add_to_cart_interrupt_reject(bot):
    bot.chat("t4", "buy P0042")
    r = bot.confirm("t4", approved=False)
    assert r["cart"] == {} and "unchanged" in r["response"]
    assert r["trace"] == ["search_catalog"]


def test_confirm_without_pending_raises(bot):
    with pytest.raises(NoPendingConfirmation):
        bot.confirm("never-used", approved=True)


def test_multi_turn_memory(bot):
    first = bot.chat("t5", "show me alternatives to the BeanCraft espresso machine")
    shown = list(dict.fromkeys(grounding.ID_RE.findall(first["response"])))  # distinct, ordered
    second_id = shown[1]
    r = bot.chat("t5", "add the second one")
    assert r["pending_confirmation"]["proposal"][0]["id"] == second_id
    bot.confirm("t5", approved=True)
    r = bot.chat("t5", "what else do I need with my cart?")
    assert r["intent"] == "complete" and r["trace"] == ["get_complements"]
    assert r["cart"] == {second_id: 1}


def test_threads_are_isolated(bot):
    bot.chat("a", "buy P0042")
    bot.confirm("a", approved=True)
    assert bot.chat("b", "what goes with my cart?")["cart"] == {}


def test_out_of_stock_not_proposed(bot):
    oos = next(p for p in bot.tools.catalog.products.values() if not p.in_stock)
    r = bot.chat("t6", f"add {oos.id}")
    assert r["pending_confirmation"] is None and "out of stock" in r["response"]


def test_validator_reprompts_once_then_passes(toolbox):
    llm = FakeLLM(hallucinate=1)  # first draft cites P9999, the retry is clean
    r = Assistant(llm=llm, tools=toolbox).chat("g1", "compare yoga mats")
    assert llm.compose_calls == 2
    assert "P9999" not in r["response"] and r["grounding"]["ok"]


def test_validator_strips_after_failed_retry(toolbox):
    llm = FakeLLM(hallucinate=2)  # both drafts hallucinate
    r = Assistant(llm=llm, tools=toolbox).chat("g2", "compare yoga mats")
    assert llm.compose_calls == 2
    assert "P9999" not in r["response"] and "$19.99" not in r["response"]
    assert r["grounding"]["stripped"] and grounding.STRIP_NOTE in r["response"]


@pytest.mark.parametrize("msg,intent", [
    ("compare the Lumora camera with alternatives", "compare"),
    ("what accessories go with a gaming console", "complete"),
    ("put a yoga mat in my basket", "add_to_cart"),
    ("hi there", "clarify"),
])
def test_fake_router(msg, intent):
    assert FakeLLM().route(msg, [], []).intent == intent
