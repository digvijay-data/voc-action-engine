from pathlib import Path

import pandas as pd
import pytest

from voc_engine.data import generate_reviews, load_reviews, normalize_columns

FIXTURE = Path(__file__).parent / "fixtures" / "amazon_style_reviews.csv"


def test_generator_is_reproducible():
    a = generate_reviews(n=200, seed=1)
    b = generate_reviews(n=200, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_generator_schema_and_ranges():
    df = generate_reviews(n=300, seed=3)
    for col in ["review_id", "date", "channel", "product", "region", "customer_tier", "rating", "text",
                "true_aspects", "true_polarity"]:
        assert col in df.columns
    assert df["rating"].between(1, 5).all()
    assert df["review_id"].is_unique


def test_normalize_maps_amazon_style_columns():
    df = load_reviews(FIXTURE)
    assert {"text", "rating", "date", "product", "review_id"} <= set(df.columns)
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df["date"].dt.year.min() >= 2000  # unix seconds parsed correctly
    assert (df["channel"] == "unknown").all()


def test_normalize_requires_text_column():
    with pytest.raises(ValueError):
        normalize_columns(pd.DataFrame({"foo": [1]}))
