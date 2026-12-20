"""End-to-end orchestration: raw feedback -> scored issues -> action plan."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import llm
from .actions import ActionCard, build_action_cards, close_the_loop_queue
from .config import Settings
from .nlp import analyze, evaluate_aspect_sentiment, evaluate_tagging, sentiment, split_sentences
from .scoring import score_aspects, weekly_aspect_complaints, weekly_sentiment
from .topics import discover_topics


@dataclass
class VOCResult:
    reviews: pd.DataFrame
    mentions: pd.DataFrame
    issues: pd.DataFrame
    actions: list[ActionCard]
    topics: pd.DataFrame
    weekly: pd.DataFrame
    weekly_aspects: pd.DataFrame
    loop_queue: pd.DataFrame
    tagging_metrics: dict = field(default_factory=dict)
    sentiment_metrics: dict = field(default_factory=dict)
    llm_used: bool = False

    @property
    def kpis(self) -> dict:
        r = self.reviews
        return {
            "reviews": int(len(r)),
            "avg_rating": round(float(r["rating"].mean()), 2) if r["rating"].notna().any() else None,
            "pct_positive": round(float((r["sentiment_label"] == "positive").mean()), 3),
            "pct_negative": round(float((r["sentiment_label"] == "negative").mean()), 3),
            "p1_issues": int((self.issues["priority"] == "P1").sum()) if len(self.issues) else 0,
            "emerging_issues": int(self.issues["emerging"].sum()) if len(self.issues) else 0,
            "critical_reviews": int(r["critical"].sum()),
        }

    def actions_frame(self) -> pd.DataFrame:
        return pd.DataFrame([a.to_dict() for a in self.actions])


def run_pipeline(df: pd.DataFrame, settings: Settings | None = None, use_llm: bool | None = None,
                 llm_client=None) -> VOCResult:
    """Run the full Voice-of-Customer pipeline on a normalised reviews frame.

    ``use_llm=None`` means "use the LLM if a key is configured".
    """
    settings = settings or Settings()
    if use_llm is None:
        use_llm = llm_available_or_client(llm_client)
    reviews, mentions = analyze(df, settings)
    issues = score_aspects(reviews, mentions, settings.weights)
    actions = build_action_cards(issues, mentions, use_llm=use_llm,
                                 evidence_k=settings.evidence_per_aspect, client=llm_client)
    topics = discover_topics(negative_sentences(reviews, settings.negative_threshold),
                             n_topics=settings.n_topics)
    return VOCResult(
        reviews=reviews,
        mentions=mentions,
        issues=issues,
        actions=actions,
        topics=topics,
        weekly=weekly_sentiment(reviews),
        weekly_aspects=weekly_aspect_complaints(mentions),
        loop_queue=close_the_loop_queue(reviews),
        tagging_metrics=evaluate_tagging(reviews),
        sentiment_metrics=evaluate_aspect_sentiment(reviews, mentions),
        llm_used=any(a.source == "llm" for a in actions),
    )


def llm_available_or_client(client) -> bool:
    return client is not None or llm.llm_available()


def negative_sentences(reviews: pd.DataFrame, threshold: float = -0.05) -> pd.Series:
    """Negative sentences from negative/neutral reviews — cleaner input for topic modelling."""
    pool = reviews.loc[reviews["sentiment_label"] != "positive", "clean_text"]
    out = [s for text in pool for s in split_sentences(text) if sentiment(s) < threshold]
    return pd.Series(out, dtype=str)
