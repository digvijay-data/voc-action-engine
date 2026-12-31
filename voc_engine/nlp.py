"""NLP layer: cleaning, sentence-level sentiment and aspect-based sentiment.

Design choice: **aspect-based sentiment at sentence level**. A review like
"Taste is amazing but the container leaked" is positive about *taste* and
negative about *packaging*. Scoring the whole review would hide that, so we
split into sentences, tag each sentence with aspects from the taxonomy and
score each sentence with VADER (patched with Hinglish / food vocabulary).
The star rating, when present, is blended in as a weak prior.
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .config import ASPECTS, LEXICON_PATCH, PHRASE_SENTIMENT, Settings
from .safety import incident
from .sentiment_model import get_model

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\s+(?:but|however|although)\s+", re.IGNORECASE)
_WS = re.compile(r"\s+")
_URL = re.compile(r"https?://\S+")


def clean_text(text: str) -> str:
    text = _URL.sub(" ", str(text))
    text = text.replace("<br />", " ").replace("<br/>", " ")
    return _WS.sub(" ", text).strip()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]


@lru_cache(maxsize=1)
def get_analyzer() -> SentimentIntensityAnalyzer:
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(LEXICON_PATCH)
    return analyzer


def _kw_pattern(keywords: tuple[str, ...]) -> re.Pattern[str]:
    alts = "|".join(re.escape(k) for k in sorted(keywords, key=len, reverse=True))
    return re.compile(rf"\b(?:{alts})(?:s|es|ed|d|ing)?\b", re.IGNORECASE)


ASPECT_PATTERNS = {key: _kw_pattern(a.keywords) for key, a in ASPECTS.items()}


# "Found a hair in it, disgusting" is a safety complaint, not a comment on the recipe.
_DISGUST = re.compile(r"\b(?:disgusting|gross|yuck|inedible)\b", re.IGNORECASE)


def tag_aspects(sentence: str) -> list[str]:
    tags = [key for key, pat in ASPECT_PATTERNS.items() if pat.search(sentence)]
    if "taste" in tags and "food_safety" in tags and not ASPECT_PATTERNS["taste"].search(_DISGUST.sub(" ", sentence)):
        tags.remove("taste")
    return tags


_PHRASES = [(re.compile(rf"\b{re.escape(p)}\b", re.IGNORECASE), v) for p, v in PHRASE_SENTIMENT.items()]


# Share of the score that comes from the trained model; the rest is VADER with the Hinglish and food
# vocabulary, which the model (trained on English reviews) doesn't know.
MODEL_WEIGHT = 0.8


def sentiment(text: str) -> float:
    """Score from -1 to 1: trained model blended with VADER, nudged by domain expressions."""
    vader = get_analyzer().polarity_scores(text)["compound"]
    score = MODEL_WEIGHT * get_model().score(text) + (1 - MODEL_WEIGHT) * vader
    nudge = sum(v for pat, v in _PHRASES if pat.search(text))
    return float(np.clip(score + nudge, -1.0, 1.0))


def _rating_prior(rating: float) -> float | None:
    if rating is None or (isinstance(rating, float) and np.isnan(rating)):
        return None
    return float(np.clip((rating - 3.0) / 2.0, -1, 1))  # 1 star -> -1, 5 stars -> +1


def analyze(df: pd.DataFrame, settings: Settings | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every review.

    Returns
    -------
    reviews : one row per review with ``sentiment``, ``sentiment_label``,
              ``aspects`` (list) ``critical`` flag and ``incident`` type added.
    mentions : one row per (review, aspect) with aspect-level sentiment —
               the unit that the scoring/actions layer aggregates.
    """
    settings = settings or Settings()
    reviews = df.copy()
    reviews["clean_text"] = reviews["text"].map(clean_text)

    review_scores, review_aspects, review_incidents, mention_rows = [], [], [], []
    for row in reviews.itertuples(index=False):
        sentences = split_sentences(row.clean_text) or [row.clean_text]
        sent_scores = [sentiment(s) for s in sentences]
        text_score = float(np.mean(sent_scores)) if sent_scores else 0.0
        # Whole-text compound catches negation across sentences; average both.
        text_score = 0.5 * text_score + 0.5 * sentiment(row.clean_text)
        prior = _rating_prior(row.rating)
        score = text_score if prior is None else 0.75 * text_score + 0.25 * prior
        review_scores.append(score)

        per_aspect: dict[str, list[float]] = {}
        snippets: dict[str, list[str]] = {}
        critical_aspects: set[str] = set()
        incidents: list[str] = []
        for s, s_score in zip(sentences, sent_scores):
            # A sentence of praise ("no more allergic reactions!") isn't an incident.
            kind = incident(s) if s_score < settings.incident_max_sentiment else None
            tags = tag_aspects(s)
            if kind:
                incidents.append(kind)
                if not {"food_safety", "labelling"} & set(tags):
                    tags.append("food_safety")
            for a in tags:
                per_aspect.setdefault(a, []).append(s_score)
                snippets.setdefault(a, []).append(s)
                if kind:
                    critical_aspects.add(a)
        review_aspects.append(sorted(per_aspect))
        review_incidents.append(incidents[0] if incidents else "")
        for a, scores in per_aspect.items():
            a_score = float(np.mean(scores))
            # Neutral-sounding complaint ("never arrived") in a 1-star review
            # should still count as negative: lean on the rating when unsure.
            if abs(a_score) < 0.05 and prior is not None:
                a_score = 0.5 * prior
            mention_rows.append({"review_id": row.review_id, "aspect": a, "aspect_sentiment": a_score,
                                 "critical_mention": a in critical_aspects,
                                 "snippet": " ".join(snippets[a])})

    reviews["sentiment"] = review_scores
    reviews["sentiment_label"] = pd.cut(
        reviews["sentiment"],
        bins=[-np.inf, settings.negative_threshold, settings.positive_threshold, np.inf],
        labels=["negative", "neutral", "positive"],
    ).astype(str)
    reviews["aspects"] = review_aspects
    reviews["incident"] = review_incidents
    reviews["critical"] = reviews["incident"] != ""

    mentions = pd.DataFrame(mention_rows, columns=["review_id", "aspect", "aspect_sentiment",
                                                     "critical_mention", "snippet"])
    meta_cols = ["review_id", "date", "channel", "product", "region", "customer_tier", "rating",
                 "clean_text", "critical"]
    mentions = mentions.merge(reviews[meta_cols], on="review_id", how="left")
    mentions["is_negative"] = mentions["aspect_sentiment"] < settings.negative_threshold
    return reviews, mentions


def evaluate_tagging(reviews: pd.DataFrame) -> dict[str, float]:
    """Micro precision / recall / F1 of aspect tagging vs ``true_aspects``."""
    if "true_aspects" not in reviews.columns:
        return {}
    tp = fp = fn = 0
    for pred, truth in zip(reviews["aspects"], reviews["true_aspects"].fillna("")):
        t = set(filter(None, str(truth).split("|")))
        p = set(pred)
        tp += len(p & t)
        fp += len(p - t)
        fn += len(t - p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def evaluate_aspect_sentiment(reviews: pd.DataFrame, mentions: pd.DataFrame) -> dict[str, float]:
    """Accuracy of negative/positive calls on correctly tagged aspects vs ``true_polarity``."""
    if "true_polarity" not in reviews.columns or mentions.empty:
        return {}
    truth = {}
    for rid, pol in zip(reviews["review_id"], reviews["true_polarity"].fillna("")):
        for item in filter(None, str(pol).split("|")):
            a, label = item.split(":")
            truth[(rid, a)] = label == "neg"
    pairs = [(truth[(r, a)], bool(n)) for r, a, n in
             zip(mentions["review_id"], mentions["aspect"], mentions["is_negative"]) if (r, a) in truth]
    if not pairs:
        return {}
    correct = sum(t == p for t, p in pairs)
    tp = sum(t and p for t, p in pairs)
    pred_neg = sum(p for _, p in pairs)
    true_neg = sum(t for t, _ in pairs)
    return {
        "accuracy": round(correct / len(pairs), 3),
        "complaint_precision": round(tp / pred_neg, 3) if pred_neg else 0.0,
        "complaint_recall": round(tp / true_neg, 3) if true_neg else 0.0,
        "n": len(pairs),
    }
