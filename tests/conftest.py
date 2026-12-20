import pytest

from voc_engine import generate_reviews, normalize_columns, run_pipeline


@pytest.fixture(scope="session")
def sample_df():
    return normalize_columns(generate_reviews(n=1200, seed=7))


@pytest.fixture(scope="session")
def result(sample_df):
    return run_pipeline(sample_df, use_llm=False)
