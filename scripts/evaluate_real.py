"""Check the engine on real Amazon food reviews.

    python scripts/evaluate_real.py --data <folder with amazon_review_full_csv/>

* Sentiment: every packaged-food review in the benchmark's official test split, scored against its
  own star rating (3-star reviews are left out). Ratings are hidden from the engine.
* Issue tagging: the labelled reviews in data/real_review_labels.csv. The "dev" rows were used to
  extend the keyword taxonomy, the "test" rows were labelled afterwards and only scored.
* Food-safety alerts: 130 food reviews from the train split that contain a safety word, labelled after
  the patterns in voc_engine/safety.py were finished (data/real_incident_labels.csv).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from voc_engine import nlp  # noqa: E402
from voc_engine.data import normalize_columns  # noqa: E402
from voc_engine.nlp import clean_text  # noqa: E402
from voc_engine.real_data import load_amazon, packaged_food  # noqa: E402
from voc_engine.safety import review_incident  # noqa: E402


def sentiment_metrics(reviews: pd.DataFrame) -> dict:
    scored, _ = nlp.analyze(normalize_columns(pd.DataFrame({"text": reviews.text})))
    unhappy, flagged = (reviews.stars < 3).to_numpy(), (scored.sentiment < -0.05).to_numpy()
    correct = ((scored.sentiment > 0).to_numpy() != unhappy).mean()
    return {"reviews": len(reviews), "accuracy": round(float(correct), 3),
            "complaints_caught": round(float(flagged[unhappy].mean()), 3),
            "complaint_precision": round(float(unhappy[flagged].mean()), 3)}


def aspect_metrics(reviews: pd.DataFrame, labels: pd.DataFrame) -> dict:
    tp = fp = fn = right = judged = 0
    texts = reviews.text.reindex(labels.row)
    _, mentions = nlp.analyze(normalize_columns(pd.DataFrame({"review_id": labels.row.to_numpy(),
                                                             "text": texts.to_numpy()})))
    predicted = {row: dict(zip(g.aspect, g.is_negative)) for row, g in mentions.groupby("review_id")}
    for row, aspects in zip(labels.row, labels.aspects):
        gold = dict(item.split(":") for item in aspects.split("|"))
        pred = predicted.get(row, {})
        tp += len(gold.keys() & pred.keys())
        fp += len(pred.keys() - gold.keys())
        fn += len(gold.keys() - pred.keys())
        for aspect in gold.keys() & pred.keys():
            if gold[aspect] != "mixed":
                judged += 1
                right += (gold[aspect] == "neg") == pred[aspect]
    p, r = tp / (tp + fp), tp / (tp + fn)
    return {"reviews": len(labels), "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3), "polarity_accuracy": round(right / judged, 3), "mentions": judged}


def safety_metrics(reviews: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Food-safety alerts against reviews labelled as reporting a real incident or not."""
    alert = pd.Series([bool(review_incident(clean_text(t), nlp.sentiment)) for t in reviews.text.reindex(labels.row)])
    real = labels.incident.astype(bool).reset_index(drop=True)
    hits = int((alert & real).sum())
    return {"reviews": len(labels), "incidents": int(real.sum()), "found": hits, "alerts": int(alert.sum()),
            "recall": round(hits / int(real.sum()), 3), "precision": round(hits / int(alert.sum()), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()
    amazon = load_amazon(args.data, "test")
    food = packaged_food(amazon)
    food = food[food.stars != 3]
    labels = pd.read_csv(ROOT / "data/real_review_labels.csv")
    result = {"sentiment": sentiment_metrics(food)}
    blend, nlp.MODEL_WEIGHT = nlp.MODEL_WEIGHT, 0.0
    result["sentiment_vader_only"] = sentiment_metrics(food)
    nlp.MODEL_WEIGHT = blend
    for split, rows in labels.groupby("split"):
        result[f"issue_tagging_{split}"] = aspect_metrics(amazon, rows)
    safety = pd.read_csv(ROOT / "data/real_incident_labels.csv")
    result["food_safety_alerts_test"] = safety_metrics(load_amazon(args.data, "train"), safety)
    (ROOT / "outputs/real_review_eval.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
