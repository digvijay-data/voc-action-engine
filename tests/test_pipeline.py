from tests.test_data import FIXTURE
from voc_engine import normalize_columns, run_pipeline
from voc_engine.data import load_reviews
from voc_engine.report import save_outputs, to_markdown


def test_planted_packaging_issue_is_detected(result):
    top = result.issues.iloc[0]
    packaging = result.issues.set_index("aspect").loc["packaging"]
    assert packaging["emerging"], "the planted packaging-leak spike should be flagged as emerging"
    assert packaging["priority"] == "P1"
    assert "Dal Makhani" in packaging["hotspot"]
    assert top["priority"] == "P1"


def test_food_safety_is_always_p1(result):
    fs = result.issues.set_index("aspect").loc["food_safety"]
    assert fs["critical_mentions"] >= 3
    assert fs["priority"] == "P1"


def test_issues_sorted_and_scored(result):
    assert result.issues["priority_score"].between(0, 100).all()
    order = {"P1": 0, "P2": 1, "P3": 2}
    ranks = result.issues["priority"].map(order).tolist()
    assert ranks == sorted(ranks)


def test_action_cards_have_owner_evidence_and_kpi(result):
    assert result.actions
    for card in result.actions:
        assert card.owner and card.kpi and card.quick_win and card.strategic_fix
        assert "{hotspot}" not in card.quick_win
    assert all(len(c.evidence) > 0 for c in result.actions if c.priority == "P1")
    assert not result.llm_used


def test_quality_metrics_on_labelled_data(result):
    assert result.tagging_metrics["f1"] > 0.9
    assert result.sentiment_metrics["accuracy"] > 0.9


def test_close_the_loop_queue(result):
    q = result.loop_queue
    assert len(q) > 0
    assert q.iloc[0]["urgency"].startswith("Critical")
    assert q["suggested_reply"].str.len().gt(20).all()


def test_topics_discovered(result):
    assert len(result.topics) >= 3
    assert result.topics["size"].sum() > 0


def test_report_and_outputs(result, tmp_path):
    md = to_markdown(result)
    assert "## Prioritised issues" in md and "Packaging & Leakage" in md
    paths = save_outputs(result, tmp_path)
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 0


def test_runs_on_minimal_external_csv():
    res = run_pipeline(load_reviews(FIXTURE), use_llm=False)
    assert res.kpis["reviews"] == len(load_reviews(FIXTURE))
    assert len(res.issues) > 0


def test_text_only_input_works():
    import pandas as pd

    df = normalize_columns(pd.DataFrame({"review": ["Late delivery and leaked box"] * 5 + ["Tasty!"] * 5}))
    res = run_pipeline(df, use_llm=False)
    assert set(res.issues["aspect"]) >= {"delivery", "packaging"}
