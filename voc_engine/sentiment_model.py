"""Sentiment model learned from star ratings on real reviews.

VADER counts emotional words, so it misses complaints that carry none ("no flavor at all", "hard
as a rock"). This logistic regression over word 1-2 grams was trained by
``scripts/train_sentiment.py`` on about 185,000 real Amazon and Yelp reviews. It ships as a small
``.npz`` file and needs only NumPy.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).with_name("sentiment_model.npz")
_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|!")


def tokenize(text: str) -> list[str]:
    words = _TOKEN.findall(text.lower().replace("\u2019", "'"))
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


class SentimentModel:
    def __init__(self, path: Path = MODEL_PATH):
        with np.load(path, allow_pickle=False) as data:
            grams = json.loads(str(data["vocab"]))
            idf, coef = data["idf"].astype(float), data["coef"].astype(float)
            self.weights = {g: (i, c) for g, i, c in zip(grams, idf, coef)}
            self.intercept = float(data["intercept"])

    def score(self, text: str) -> float:
        """-1 (surely negative) to +1 (surely positive); 0 when no word is known."""
        counts = Counter(g for g in tokenize(text) if g in self.weights)
        if not counts:
            return 0.0
        norm = total = 0.0
        for gram, n in counts.items():
            idf, coef = self.weights[gram]
            value = (1 + math.log(n)) * idf
            norm += value * value
            total += value * coef
        return math.tanh((total / math.sqrt(norm) + self.intercept) / 2)


@lru_cache(maxsize=1)
def get_model() -> SentimentModel:
    return SentimentModel()
