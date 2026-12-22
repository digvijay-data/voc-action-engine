"""Train the sentiment model on real star-rated reviews.

Data: the Amazon and Yelp "review full" benchmarks of Zhang, Zhao & LeCun (2015), about 840 MB:

    base=https://s3.amazonaws.com/fast-ai-nlp
    curl -O $base/amazon_review_full_csv.tgz && tar xzf amazon_review_full_csv.tgz
    curl -O $base/yelp_review_full_csv.tgz && tar xzf yelp_review_full_csv.tgz
    python scripts/train_sentiment.py --data .

The review texts are not redistributed here; only the learned word weights are.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from voc_engine.real_data import load_amazon, load_yelp, packaged_food  # noqa: E402
from voc_engine.sentiment_model import MODEL_PATH, tokenize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder holding the two extracted datasets")
    ap.add_argument("--max-features", type=int, default=40000)
    args = ap.parse_args()

    amazon = load_amazon(args.data, "train")
    food = packaged_food(amazon)
    amazon = amazon[amazon.stars != 3].sample(90000, random_state=0)
    yelp = load_yelp(args.data, "train")
    yelp = yelp[(yelp.stars != 3) & (yelp.text.str.len() < 900)].sample(90000, random_state=0)
    train = pd.concat([amazon, yelp, food[food.stars != 3]]).drop_duplicates("text")
    print(f"{len(train):,} reviews, {len(food):,} of them about packaged food")

    vec = TfidfVectorizer(analyzer=tokenize, min_df=5, max_features=args.max_features, sublinear_tf=True)
    X = vec.fit_transform(train.text)
    clf = LogisticRegression(max_iter=500).fit(X, train.stars > 3)
    np.savez_compressed(MODEL_PATH, vocab=np.array(json.dumps(vec.get_feature_names_out().tolist())),
                        idf=vec.idf_.astype(np.float16), coef=clf.coef_[0].astype(np.float16),
                        intercept=clf.intercept_[0])
    print(f"saved {MODEL_PATH.name}: {MODEL_PATH.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
