import pandas as pd
import pytest

from voc_engine.actions import close_the_loop_queue
from voc_engine.nlp import analyze, clean_text, sentiment, split_sentences, tag_aspects
from voc_engine.safety import incident
from voc_engine.sentiment_model import get_model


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


def test_complaints_without_emotional_words():
    # VADER alone scores these as neutral or positive.
    assert sentiment("No flavor at all, it was like I put nothing in the batter.") < -0.05
    assert sentiment("These taste like cardboard and I threw the box away.") < -0.05


def test_real_review_vocabulary():
    assert "food_safety" in tag_aspects("The whole case was stale")
    assert "price" in tag_aspects("A little pricey for a small box")
    assert "food_safety" not in tag_aspects("A sweet and sour candy")
    assert "packaging" not in tag_aspects("Beans are packed with protein")


def test_model_handles_unknown_text():
    assert get_model().score("") == 0.0
    assert get_model().score("\u0938\u094d\u0935\u093e\u0926") == 0.0


def test_disgust_about_contamination_is_not_a_taste_complaint():
    assert tag_aspects("Found a hair in the food, disgusting.") == ["food_safety"]
    assert tag_aspects("The sauce was disgusting.") == ["taste"]


@pytest.mark.parametrize(("text", "kind"), [
    ("One of the bags was covered in mold.", "mould"),
    ("They sent me boxes that expired two years ago.", "past its date"),
    ("My daughter got very sick after eating it.", "illness"),
    ("Tiny bugs were crawling in the packet.", "insect or pest"),
    ("Allergen info missing, it contains nuts and my son has an allergy.", "allergen"),
])
def test_real_incidents_are_flagged(text, kind):
    assert incident(text) == kind


@pytest.mark.parametrize("text", [
    "The shortbread comes out of these molds easily.",
    "I have a wheat allergy and these crackers are perfect.",
    "It tastes like vomit.",
    "The tea was not expired, it just had no flavour.",
    "My coupon had expired at checkout.",
    "I got sick of the fake sweetness.",
])
def test_harmless_uses_of_safety_words_are_not_flagged(text):
    assert incident(text) is None


def test_incident_reaches_the_callback_queue_with_its_reason():
    df = pd.DataFrame({
        "review_id": ["A"], "date": pd.to_datetime(["2026-01-01"]), "rating": [1], "channel": "x", "product": "p",
        "region": "r", "customer_tier": "new", "text": ["Got sick after eating this, awful."],
    })
    queue = close_the_loop_queue(analyze(df)[0])
    assert queue.loc[0, "reason"] == "Food safety: illness"
