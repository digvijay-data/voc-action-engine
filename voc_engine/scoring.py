"""Turn aspect mentions into a ranked list of issues.

For each aspect we compute transparent drivers and combine them into a
0-100 **priority score**:

=================  =====================================================
driver             meaning
=================  =====================================================
volume             share of all reviews that complain about the aspect
negativity         % of the aspect's mentions that are negative
intensity          how strongly negative those complaints are
trend              growth of complaints: last 4 weeks vs prior 8 weeks
severity           business / food-safety severity from the taxonomy
value_at_risk      complaints weighted by customer tier (premium > new)
=================  =====================================================

Each driver is min-max normalised across aspects, weighted (see
``config.ScoringWeights``) and summed. Any aspect with a food-safety
"critical" mention is forced to P1 regardless of volume.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ASPECTS, CUSTOMER_TIER_VALUE, ScoringWeights


def _minmax(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    rng = s.max() - s.min()
    if not np.isfinite(rng) or rng == 0:
        return pd.Series(0.5 if s.max() > 0 else 0.0, index=s.index)
    return (s - s.min()) / rng


def trend_stats(mentions: pd.DataFrame, w: ScoringWeights) -> pd.DataFrame:
    """Complaint counts in the recent window vs a per-period baseline."""
    neg = mentions[mentions["is_negative"]]
    if neg.empty:
        return pd.DataFrame(columns=["recent_neg", "baseline_neg_per_window", "trend_ratio"])
    end = pd.to_datetime(mentions["date"]).max()
    recent_start = end - pd.Timedelta(days=w.recent_days)
    base_start = recent_start - pd.Timedelta(days=w.baseline_days)
    d = pd.to_datetime(neg["date"])
    recent = neg[d > recent_start].groupby("aspect").size()
    base = neg[(d > base_start) & (d <= recent_start)].groupby("aspect").size()
    base_per_window = base * (w.recent_days / w.baseline_days)
    out = pd.DataFrame({"recent_neg": recent, "baseline_neg_per_window": base_per_window}).fillna(0)
    # +1 smoothing so small counts don't explode the ratio
    out["trend_ratio"] = (out["recent_neg"] + 1) / (out["baseline_neg_per_window"] + 1)
    return out


def segment_hotspot(mentions: pd.DataFrame, aspect: str,
                    dims: tuple[str, ...] = ("product", "region", "channel"),
                    min_lift: float = 1.3) -> dict:
    """Find the segment value that over-indexes most on complaints about ``aspect``.

    Lift = (segment's share of this aspect's complaints) / (segment's share of all mentions).
    Requires a minimum support so tiny segments don't win by chance.
    """
    neg = mentions[(mentions["aspect"] == aspect) & mentions["is_negative"]]
    best = {"dimension": None, "value": None, "lift": 1.0, "count": 0}
    if len(neg) < 5:
        return best
    base = mentions.drop_duplicates("review_id")
    for dim in dims:
        if dim not in mentions or base[dim].nunique() <= 1:
            continue
        share_neg = neg[dim].value_counts(normalize=True)
        share_all = base[dim].value_counts(normalize=True)
        counts = neg[dim].value_counts()
        lift = (share_neg / share_all).dropna()
        lift = lift[counts.reindex(lift.index).fillna(0) >= max(5, 0.1 * len(neg))]
        if not lift.empty and lift.max() >= min_lift and lift.max() > best["lift"]:
            v = lift.idxmax()
            best = {"dimension": dim, "value": v, "lift": round(float(lift.max()), 2),
                    "count": int(counts[v])}
    return best


def score_aspects(reviews: pd.DataFrame, mentions: pd.DataFrame,
                  w: ScoringWeights | None = None) -> pd.DataFrame:
    w = w or ScoringWeights()
    n_reviews = max(len(reviews), 1)
    if mentions.empty:
        return pd.DataFrame()
    m = mentions.copy()
    m["tier_value"] = m["customer_tier"].map(CUSTOMER_TIER_VALUE).fillna(1.0)
    neg = m[m["is_negative"]]

    g = m.groupby("aspect")
    agg = pd.DataFrame({
        "mentions": g.size(),
        "avg_sentiment": g["aspect_sentiment"].mean(),
    })
    ng = neg.groupby("aspect")
    agg["negative_mentions"] = ng.size()
    agg["intensity"] = -ng["aspect_sentiment"].mean()
    agg["value_at_risk"] = ng["tier_value"].sum()
    agg["critical_mentions"] = neg[neg["critical_mention"]].groupby("aspect").size()
    agg["avg_rating_when_mentioned"] = g["rating"].mean()
    agg = agg.fillna({"negative_mentions": 0, "intensity": 0, "value_at_risk": 0,
                      "critical_mentions": 0})
    agg["negative_rate"] = agg["negative_mentions"] / agg["mentions"]
    agg["complaint_share"] = agg["negative_mentions"] / n_reviews
    agg = agg.join(trend_stats(m, w), how="left").fillna(
        {"recent_neg": 0, "baseline_neg_per_window": 0, "trend_ratio": 1.0})
    agg["severity"] = [ASPECTS[a].severity for a in agg.index]

    score = (
        w.volume * _minmax(agg["complaint_share"])
        + w.negativity * agg["negative_rate"].clip(0, 1)
        + w.intensity * agg["intensity"].clip(0, 1)
        + w.trend * _minmax(np.log(agg["trend_ratio"].clip(lower=0.25)).clip(lower=0))
        + w.severity * agg["severity"]
        + w.value_at_risk * _minmax(agg["value_at_risk"])
    )
    total_w = w.volume + w.negativity + w.intensity + w.trend + w.severity + w.value_at_risk
    agg["priority_score"] = (100 * score / total_w).round(1)
    agg["emerging"] = (agg["trend_ratio"] >= w.emerging_ratio) & (agg["recent_neg"] >= w.emerging_min_count)
    agg["priority"] = np.select(
        [(agg["priority_score"] >= w.p1_threshold) | (agg["critical_mentions"] >= 3),
         agg["priority_score"] >= w.p2_threshold],
        ["P1", "P2"], default="P3")
    agg["label"] = [ASPECTS[a].label for a in agg.index]
    agg["owner"] = [ASPECTS[a].owner for a in agg.index]
    hot = {a: segment_hotspot(m, a) for a in agg.index}
    agg["hotspot"] = [
        f"{h['value']} ({h['dimension']}, {h['lift']}x)" if h["value"] else "no single hotspot"
        for h in hot.values()
    ]
    agg["hotspot_value"] = [h["value"] or "all segments" for h in hot.values()]
    agg = agg.reset_index().rename(columns={"index": "aspect"})
    # Within a priority level, an issue that is spiking now goes ahead of steady background complaints.
    return agg.sort_values(["priority", "emerging", "priority_score"],
                           ascending=[True, False, False]).reset_index(drop=True)


def _complete_weeks(dates: pd.Series, last_date) -> pd.Series:
    """Week start per row; rows in a trailing partial week become NaT (dropped)."""
    week = pd.to_datetime(dates).dt.to_period("W").dt.start_time
    last_full = pd.Timestamp(last_date) - pd.Timedelta(days=6)
    return week.where(week <= last_full)


def weekly_sentiment(reviews: pd.DataFrame) -> pd.DataFrame:
    r = reviews.copy()
    r["week"] = _complete_weeks(r["date"], pd.to_datetime(r["date"]).max())
    r = r.dropna(subset=["week"])
    out = r.groupby("week").agg(
        reviews=("review_id", "count"),
        avg_sentiment=("sentiment", "mean"),
        pct_negative=("sentiment_label", lambda s: (s == "negative").mean()),
        avg_rating=("rating", "mean"),
    )
    return out.reset_index()


def weekly_aspect_complaints(mentions: pd.DataFrame) -> pd.DataFrame:
    neg = mentions[mentions["is_negative"]].copy()
    neg["week"] = _complete_weeks(neg["date"], pd.to_datetime(mentions["date"]).max())
    neg = neg.dropna(subset=["week"])
    out = neg.groupby(["week", "aspect"]).size().rename("complaints").reset_index()
    out["label"] = out["aspect"].map(lambda a: ASPECTS[a].label)
    return out
