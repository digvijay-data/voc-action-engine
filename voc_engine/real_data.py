"""Loaders for the public Amazon and Yelp review benchmarks (training and evaluation only)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

_FOOD = (r"\b(?:cereal|granola|oatmeal|snack bars?|protein bars?|coffee beans|k-?cups?|decaf|chocolates?|candy|cookies|"
         r"crackers|tea bags|green tea|sauce|seasoning|spices?|jerky|almonds|cashews|peanut butter|olive oil|noodles|"
         r"soup|honey|syrup|gluten[- ]free)\b")
_EATING = (r"\b(?:tast(?:e|es|ed|y|ing)|flavou?r(?:s|ed|ful)?|delicious|yummy|stale|bland|eat|ate|eating|drink)\b")
_NOT_FOOD = (r"\b(?:book|books|novel|movie|film|dvd|cd|album|song|songs|author|cookbook|recipes?|read|toy|game|grinder|"
             r"maker|machine|pot|blender|knife|pan|dog|cat|dogs|cats|puppy|kitten|shampoo|perfume|lotion|vitamins?|"
             r"band|music)\b")


def load_amazon(folder: Path, split: str) -> pd.DataFrame:
    path = Path(folder) / "amazon_review_full_csv" / f"{split}.csv"
    df = pd.read_csv(path, header=None, names=["stars", "title", "text"]).fillna("")
    return df.assign(text=df.title + ". " + df.text)[["stars", "text"]]


def load_yelp(folder: Path, split: str) -> pd.DataFrame:
    path = Path(folder) / "yelp_review_full_csv" / f"{split}.csv"
    return pd.read_csv(path, header=None, names=["stars", "text"]).fillna("")


def packaged_food(df: pd.DataFrame) -> pd.DataFrame:
    """Reviews of packaged food and drink, picked by keywords (the datasets have no categories)."""
    def has(pattern: str) -> pd.Series:
        return df.text.str.contains(pattern, case=False, regex=True)

    return df[has(_FOOD) & has(_EATING) & ~has(_NOT_FOOD)]
