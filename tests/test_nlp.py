import pandas as pd

from voc_engine.nlp import analyze, clean_text, sentiment, split_sentences, tag_aspects


def test_clean_text_strips_urls_html_and_whitespace():
    assert clean_text("Bad <br />  pack https://x.y/z  !") == "Bad pack !"


def test_split_on_sentences_and_contrast_words():
    parts = split_sentences("Taste is great but the lid leaked. Will reorder!")
    assert parts == ["Taste is great", "the lid leaked.", "Will reorder!"]


def test_sentiment_direction():
    assert sentiment("Absolutely delicious, loved it") > 0.3
    assert sentiment("The container leaked and it was spoiled") < -0.3


def test_hinglish_lexicon_patch():
    assert sentiment("packaging ekdum bekaar") < 0
    assert sentiment("swad bahut badhiya") > 0


def test_domain_phrases():
    assert sentiment("Order never arrived") < 0
    assert sentiment("Delivered on time") > 0


def test_tag_aspects_with_inflections_and_no_false_substrings():
    assert set(tag_aspects("The pouch leaked and delivery was delayed")) == {"packaging", "delivery"}
    assert "app" not in tag_aspects("I approve of this")  # no substring match on 'app'


def test_aspect_level_sentiment_separates_mixed_review():
    df = pd.DataFrame({
        "review_id": ["A"], "date": pd.to_datetime(["2026-01-01"]), "rating": [3],
        "channel": ["x"], "product": ["p"], "region": ["r"], "customer_tier": ["new"],
        "text": ["The taste is delicious but the container leaked everywhere."],
    })
    reviews, mentions = analyze(df)
    by_aspect = mentions.set_index("aspect")["aspect_sentiment"]
    assert by_aspect["taste"] > 0
    assert by_aspect["packaging"] < 0
    assert set(reviews.loc[0, "aspects"]) == {"taste", "packaging"}


def test_critical_flag():
    df = pd.DataFrame({
        "review_id": ["A", "B"], "date": pd.to_datetime(["2026-01-01"] * 2), "rating": [1, 5],
        "channel": "x", "product": "p", "region": "r", "customer_tier": "new",
        "text": ["Found mould in the box, possible food poisoning", "Lovely taste"],
    })
    reviews, mentions = analyze(df)
    assert reviews["critical"].tolist() == [True, False]
    assert mentions.loc[mentions.review_id == "A", "critical_mention"].any()
