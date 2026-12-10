import yaml

from agent.llm import FakeLLM
from agent.service import Assistant
from agent.tools import Toolbox
from evals import metrics
from evals.judge import HeuristicJudge
from evals.run import HERE, check_thresholds, run_case
from tests.conftest import needs_artifacts


def test_percentile_nearest_rank():
    xs = list(range(1, 21))  # 1..20
    assert metrics.percentile(xs, 50) == 10
    assert metrics.percentile(xs, 95) == 19
    assert metrics.percentile([5.0], 95) == 5.0
    assert metrics.percentile([], 50) is None


def test_check_thresholds():
    summary = {"a": 0.9, "b": 300.0, "c": None}
    assert check_thresholds(summary, {"a": {"min": 0.8}, "b": {"max": 500}}) == []
    fails = check_thresholds(summary, {"a": {"min": 0.95}, "b": {"max": 250}, "c": {"min": 1}})
    assert len(fails) == 3


def test_cases_file_is_well_formed():
    cases = yaml.safe_load((HERE / "cases.yaml").read_text())["cases"]
    assert len(cases) >= 30
    assert len({c["id"] for c in cases}) == len(cases)
    intents = {c["expected_intent"] for c in cases}
    assert intents == {"compare", "complete", "add_to_cart"}
    for c in cases:
        assert c["expected_tools"] and c["reference"], c["id"]


@needs_artifacts
def test_run_case_and_judge_end_to_end():
    bot = Assistant(llm=FakeLLM(), tools=Toolbox.load())
    case = {"id": "x", "input": "compare yoga mats", "expected_intent": "compare",
            "expected_tools": ["search_catalog", "get_substitutes", "get_product_details"],
            "reference": "table of yoga mats"}
    row = run_case(bot, case)
    assert row["intent"] == "compare" and row["grounded"] and row["trace"] == case[
        "expected_tools"]
    j = HeuristicJudge()(case, row)
    assert j.score == 5.0
    assert metrics.intent_accuracy([row]) == 1.0


def test_recsys_offline_beats_baselines():
    from evals import recsys_offline
    assert recsys_offline.main([]) == 0  # exits 0 only if lift beats popularity on every metric
