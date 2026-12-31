"""Insights -> actions.

For each scored issue we build an *action card*: what is happening, where it
is concentrated, evidence quotes, owner, a quick win, a strategic fix and the
KPI that proves it worked. Cards come from the playbook in ``config.py``; if
an LLM is available the brief is rewritten with Claude, grounded in the same
evidence.

We also build a **close-the-loop queue**: individual customers who should
get a personal follow-up (critical food-safety mentions, and unhappy premium
customers), each with a suggested first reply.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

from . import llm
from .config import ASPECTS, PLAYBOOK


@dataclass
class ActionCard:
    rank: int
    aspect: str
    label: str
    priority: str
    priority_score: float
    owner: str
    summary: str
    hotspot: str
    quick_win: str
    strategic_fix: str
    kpi: str
    emerging: bool
    evidence: list[str] = field(default_factory=list)
    root_causes: list[str] = field(default_factory=list)
    source: str = "rules"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["evidence"] = " | ".join(self.evidence)
        d["root_causes"] = " | ".join(self.root_causes)
        return d


def pick_evidence(mentions: pd.DataFrame, aspect: str, k: int = 3) -> list[str]:
    """Most negative, de-duplicated, reasonably short quotes for an aspect."""
    neg = mentions[(mentions["aspect"] == aspect) & mentions["is_negative"]]
    neg = neg.sort_values(["critical_mention", "aspect_sentiment"], ascending=[False, True])
    quotes, seen = [], set()
    for text in neg["snippet"]:
        key = text.lower()[:60]
        if key in seen:
            continue
        seen.add(key)
        quotes.append(text if len(text) <= 220 else text[:217] + "...")
        if len(quotes) == k:
            break
    return quotes


def _template_summary(row: pd.Series) -> str:
    parts = [
        f"{int(row.negative_mentions)} complaints ({row.negative_rate:.0%} of {int(row.mentions)} mentions are negative)",
    ]
    if row.hotspot_value != "all segments":
        parts.append(f"concentrated in {row.hotspot}")
    if row.emerging:
        parts.append(f"rising fast: {int(row.recent_neg)} in the last 4 weeks vs ~{row.baseline_neg_per_window:.0f} usual")
    elif row.trend_ratio < 0.75:
        parts.append("improving versus the previous period")
    if row.critical_mentions:
        parts.append(f"{int(row.critical_mentions)} food-safety/critical mentions")
    return "; ".join(parts) + "."


def build_action_cards(scored: pd.DataFrame, mentions: pd.DataFrame, use_llm: bool = False,
                       evidence_k: int = 3, only_negative: bool = True, client=None) -> list[ActionCard]:
    cards: list[ActionCard] = []
    rows = scored[scored["negative_mentions"] > 0] if only_negative else scored
    for rank, row in enumerate(rows.itertuples(index=False), start=1):
        play = PLAYBOOK[row.aspect]
        hotspot = row.hotspot_value
        card = ActionCard(
            rank=rank,
            aspect=row.aspect,
            label=row.label,
            priority=row.priority,
            priority_score=float(row.priority_score),
            owner=row.owner,
            summary=_template_summary(row),
            hotspot=row.hotspot,
            quick_win=play.quick_win.format(hotspot=hotspot),
            strategic_fix=play.strategic,
            kpi=play.kpi,
            emerging=bool(row.emerging),
            evidence=pick_evidence(mentions, row.aspect, evidence_k),
        )
        if use_llm and row.priority in ("P1", "P2"):
            issue = {
                "issue": row.label,
                "owner_team": row.owner,
                "priority": row.priority,
                "stats": {
                    "mentions": int(row.mentions),
                    "complaints": int(row.negative_mentions),
                    "negative_rate": round(float(row.negative_rate), 3),
                    "complaints_last_4_weeks": int(row.recent_neg),
                    "usual_complaints_per_4_weeks": round(float(row.baseline_neg_per_window), 1),
                    "critical_food_safety_mentions": int(row.critical_mentions),
                    "avg_star_rating_when_mentioned": None if pd.isna(row.avg_rating_when_mentioned)
                    else round(float(row.avg_rating_when_mentioned), 2),
                },
                "hotspot": row.hotspot,
                "customer_quotes": card.evidence,
                "default_playbook": {"quick_win": card.quick_win, "strategic": card.strategic_fix,
                                     "kpi": card.kpi},
            }
            brief = llm.generate_brief(issue, client=client)
            if brief:
                acts = brief.get("actions", [])
                card.summary = brief.get("summary", card.summary)
                card.root_causes = list(brief.get("root_cause_hypotheses", []))
                if acts:
                    card.quick_win = acts[0].get("action", card.quick_win)
                if len(acts) > 1:
                    card.strategic_fix = " ".join(a.get("action", "") for a in acts[1:]).strip()
                card.kpi = brief.get("success_metric", card.kpi)
                card.source = "llm"
        cards.append(card)
    return cards


REPLY_TEMPLATES = {
    "food_safety": ("We're very sorry — food safety is our top priority. Our Quality team has opened an "
                    "investigation for your order. Could you share the batch code and a photo? We'll call "
                    "you within 24 hours and arrange a full refund."),
    "refund": "Sorry for the wait on your refund. We've escalated it and you'll see the credit within 48 hours.",
    "packaging": ("Sorry your order arrived leaking/damaged. We've flagged the batch to our packaging team "
                  "and issued a replacement at no cost."),
    "delivery": "Apologies for the late delivery. We've raised it with our delivery partner and added a credit to your account.",
    "support": "We're sorry you didn't get a timely response. A senior team member will reach out to you today.",
}
DEFAULT_REPLY = "Thank you for the honest feedback — we're sorry we let you down. Our team will contact you to make this right."


def close_the_loop_queue(reviews: pd.DataFrame, limit: int = 50) -> pd.DataFrame:
    """Customers who need a personal follow-up, most urgent first."""
    r = reviews.copy()
    unhappy_premium = (r["customer_tier"] == "premium") & (r["sentiment_label"] == "negative") & (
        r["rating"].fillna(3) <= 2)
    q = r[r["critical"] | unhappy_premium].copy()
    if q.empty:
        return q.assign(urgency=[], reason=[], suggested_reply=[])
    q["urgency"] = q["critical"].map({True: "Critical (24h)", False: "High (48h)"})
    q["reason"] = q.apply(
        lambda x: f"Food safety: {x['incident']}" if x["critical"] else "Unhappy premium customer", axis=1)

    def reply(row) -> str:
        if row["critical"]:
            return REPLY_TEMPLATES["food_safety"]
        for a in ["food_safety", "refund", "packaging", "delivery", "support"]:
            if a in row["aspects"]:
                return REPLY_TEMPLATES[a]
        return DEFAULT_REPLY

    q["suggested_reply"] = q.apply(reply, axis=1)
    q["aspects"] = q["aspects"].map(lambda a: ", ".join(ASPECTS[x].label for x in a))
    q = q.sort_values(["critical", "sentiment"], ascending=[False, True])
    cols = ["review_id", "date", "urgency", "reason", "customer_tier", "channel", "product", "region",
            "rating", "aspects", "clean_text", "suggested_reply"]
    return q[cols].head(limit).reset_index(drop=True)
