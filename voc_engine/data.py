"""Load customer feedback from CSV, or generate a realistic synthetic dataset.

The synthetic generator models a D2C ready-meals / packaged-food brand selling
across several channels in Indian cities. It is fully seeded (reproducible) and
plants a few *known* business stories in the data so the engine's output can
be checked against ground truth:

* an **emerging packaging-leak problem** on one product in the last ~5 weeks,
* a handful of **food-safety incidents** (low volume, high severity),
* **delivery delays that improve** after a mid-period courier change,
* steady background praise/complaints about taste, price, app, support, ...

Each generated row also carries ``true_aspects`` and ``true_polarity`` columns
(pipe-separated) so aspect tagging and aspect-level sentiment can be evaluated
against ground truth.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["review_id", "date", "text"]
OPTIONAL_DEFAULTS = {
    "rating": np.nan,
    "channel": "unknown",
    "product": "unknown",
    "region": "unknown",
    "customer_tier": "regular",
}

PRODUCTS = [
    "Dal Makhani Ready Meal",
    "Paneer Butter Masala Bowl",
    "Veg Biryani Bowl",
    "Masala Oats Cup",
    "Millet Protein Granola",
    "Cold Brew Coffee",
]
CHANNELS = ["Play Store", "App Store", "Website Review", "Support Ticket", "NPS Survey"]
REGIONS = ["Bengaluru", "Mumbai", "Delhi NCR", "Pune", "Hyderabad", "Chennai"]
TIERS = ["new", "regular", "premium"]

# (positive phrases, negative phrases) per aspect.
PHRASES: dict[str, tuple[list[str], list[str]]] = {
    "delivery": (
        ["Delivery was super quick, arrived before the ETA.",
         "Delivered on time and the rider was polite.",
         "Got my order the same day, impressive delivery."],
        ["Delivery was delayed by almost two days.",
         "The order was late again, third time this month.",
         "Courier kept postponing, took ages to arrive.",
         "Order showed delivered but never arrived.",
         "Waited the whole evening, my dinner reached at 11pm."],
    ),
    "packaging": (
        ["Packaging was neat and fully sealed.",
         "Loved the eco-friendly packaging, nothing spilled."],
        ["The container leaked and gravy spilled all over the bag.",
         "Lid was not sealed properly, everything was leaking.",
         "Box was crushed and the pouch had burst.",
         "Packaging ekdum bekaar, the gravy leaked in the box.",
         "Seal was broken on arrival, oil had leaked out."],
    ),
    "taste": (
        ["Taste is amazing, feels homemade and authentic.",
         "Really delicious flavour, my kids loved it.",
         "Swad bahut accha hai, will order again.",
         "Best taste among all ready meals I have tried."],
        ["Taste was bland and the texture was soggy.",
         "Way too salty this time, not like before.",
         "Flavour has changed, it tastes cheap now.",
         "Texture was rubbery and it was undercooked."],
    ),
    "food_safety": (
        ["Ingredients tasted fresh, no preservative aftertaste."],
        ["The pack was expired when it reached me.",
         "It smelled sour and seemed spoiled on opening.",
         "Found a hair in the food, disgusting.",
         "Got a stomach upset after eating this, possible food poisoning.",
         "There was mould on the food when I opened it, totally unacceptable.",
         "Best before date was already crossed."],
    ),
    "price": (
        ["Great value for money with the current offer.",
         "Affordable compared to eating out, worth it."],
        ["Too expensive for the quantity you get.",
         "Overpriced, prices went up again without notice.",
         "Bahut mehenga hai, not worth the price."],
    ),
    "portion": (
        ["Portion is generous and very filling.",
         "Good quantity, enough for two people."],
        ["Portion size is tiny, barely 150 grams.",
         "Quantity has reduced, the bowl was half empty.",
         "Too little food for one adult."],
    ),
    "support": (
        ["Customer care resolved my issue in minutes, very helpful agent.",
         "Support team responded quickly on chat."],
        ["Customer support never responded to my ticket.",
         "The agent was rude and kept transferring my call.",
         "No reply from customer care for five days.",
         "Raised a ticket twice, still no response."],
    ),
    "app": (
        ["The app is smooth and checkout takes seconds.",
         "Love the new app, reordering is easy."],
        ["App crashed during checkout and the payment failed.",
         "UPI payment got deducted but the order failed in the app.",
         "Coupon is not applying in the cart, buggy app.",
         "OTP never comes so I can't login."],
    ),
    "refund": (
        ["Refund was credited within a day, smooth process.",
         "Got a quick replacement without any hassle."],
        ["Still waiting for my refund after two weeks.",
         "They refused a refund even though the item was damaged.",
         "Cancellation done but money back never came."],
    ),
    "labelling": (
        ["Clear nutrition label, protein and calories are mentioned.",
         "Love that the ingredients list is short and clean."],
        ["Label says no added sugar but ingredients list jaggery syrup.",
         "Allergen info missing, it contains nuts and my son has an allergy.",
         "Calories on the label don't match the website.",
         "Protein claim on the pack looks misleading."],
    ),
}

FILLERS_POS = ["Overall happy.", "Will recommend to friends.", "Keep it up!", "", "", ""]
FILLERS_NEG = ["Very disappointed.", "Not ordering again.", "Please fix this.",
               "Expected better from you.", "", ""]

# Relative frequency of each aspect being discussed, and P(negative | aspect).
ASPECT_MIX = {
    "delivery": (0.16, 0.55), "packaging": (0.09, 0.40), "taste": (0.22, 0.28),
    "food_safety": (0.035, 0.85), "price": (0.12, 0.45), "portion": (0.08, 0.45),
    "support": (0.08, 0.55), "app": (0.09, 0.45), "refund": (0.06, 0.6),
    "labelling": (0.04, 0.5),
}


def _rating_from_polarity(neg_count: int, pos_count: int, rng: random.Random) -> int:
    if neg_count and not pos_count:
        return rng.choices([1, 2, 3], weights=[0.5, 0.35, 0.15])[0]
    if pos_count and not neg_count:
        return rng.choices([3, 4, 5], weights=[0.1, 0.35, 0.55])[0]
    return rng.choices([2, 3, 4], weights=[0.3, 0.45, 0.25])[0]


def generate_reviews(
    n: int = 3000,
    start: date = date(2026, 6, 1),
    end: date = date(2026, 11, 30),
    seed: int = 42,
) -> pd.DataFrame:
    """Generate ``n`` synthetic but realistic multi-channel reviews."""
    rng = random.Random(seed)
    span = (end - start).days
    keys = list(ASPECT_MIX)
    weights = [ASPECT_MIX[k][0] for k in keys]
    leak_start = end - timedelta(days=35)
    courier_fix = start + timedelta(days=span // 2)

    rows = []
    for i in range(n):
        d = start + timedelta(days=rng.randint(0, span))
        product = rng.choice(PRODUCTS)
        region = rng.choice(REGIONS)
        n_aspects = rng.choices([1, 2, 3], weights=[0.55, 0.35, 0.10])[0]
        aspects = list(dict.fromkeys(rng.choices(keys, weights=weights, k=n_aspects)))

        # Story 1: emerging packaging leak on Dal Makhani (mainly Pune & Mumbai).
        if d >= leak_start and product == "Dal Makhani Ready Meal" and rng.random() < 0.65:
            if "packaging" not in aspects:
                aspects.insert(0, "packaging")
            if region not in ("Pune", "Mumbai") and rng.random() < 0.6:
                region = rng.choice(["Pune", "Mumbai"])

        parts, true_aspects, polarity, neg, pos = [], [], [], 0, 0
        for a in aspects:
            p_neg = ASPECT_MIX[a][1]
            if a == "packaging" and d >= leak_start and product == "Dal Makhani Ready Meal":
                p_neg = 0.95
            if a == "delivery":  # Story 3: delays improve after courier change
                p_neg = 0.7 if d < courier_fix else 0.35
            is_neg = rng.random() < p_neg
            bank = PHRASES[a][1] if is_neg else PHRASES[a][0]
            parts.append(rng.choice(bank))
            true_aspects.append(a)
            polarity.append(f"{a}:{'neg' if is_neg else 'pos'}")
            neg += is_neg
            pos += not is_neg
        filler = rng.choice(FILLERS_NEG if neg > pos else FILLERS_POS)
        if filler:
            parts.append(filler)
        text = " ".join(parts)
        if rng.random() < 0.08:  # a little real-world noise
            text = text.lower()
        rows.append(
            {
                "review_id": f"R{i + 1:05d}",
                "date": d.isoformat(),
                "channel": rng.choices(CHANNELS, weights=[0.32, 0.18, 0.2, 0.18, 0.12])[0],
                "product": product,
                "region": region,
                "customer_tier": rng.choices(TIERS, weights=[0.35, 0.45, 0.20])[0],
                "rating": _rating_from_polarity(neg, pos, rng),
                "text": text,
                "true_aspects": "|".join(true_aspects),
                "true_polarity": "|".join(polarity),
            }
        )
    df = pd.DataFrame(rows).sort_values("date", kind="stable").reset_index(drop=True)
    return df


# Common column names in public review datasets -> our schema.
COLUMN_ALIASES = {
    "text": ["text", "review", "review_text", "reviewtext", "content", "comment", "feedback",
             "body", "verbatim"],
    "date": ["date", "time", "timestamp", "created_at", "review_date", "submitted_at"],
    "rating": ["rating", "score", "stars", "star_rating", "overall"],
    "review_id": ["review_id", "id", "reviewid", "ticket_id"],
    "product": ["product", "productid", "product_id", "sku", "item", "asin"],
    "channel": ["channel", "source", "platform"],
    "region": ["region", "city", "location", "state"],
    "customer_tier": ["customer_tier", "tier", "segment"],
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map arbitrary review exports onto the engine's schema."""
    lower = {c.lower().strip(): c for c in df.columns}
    rename = {}
    for target, aliases in COLUMN_ALIASES.items():
        if target in df.columns:
            continue
        for alias in aliases:
            if alias in lower and lower[alias] not in rename:
                rename[lower[alias]] = target
                break
    out = df.rename(columns=rename).copy()
    if "text" not in out.columns:
        raise ValueError(
            "Could not find a text column. Expected one of: " + ", ".join(COLUMN_ALIASES["text"])
        )
    if "review_id" not in out.columns:
        out["review_id"] = [f"R{i + 1:05d}" for i in range(len(out))]
    if "date" not in out.columns:
        out["date"] = pd.Timestamp.today().normalize()
    # Unix epoch seconds (e.g. Amazon Fine Food Reviews 'Time') -> datetime
    if pd.api.types.is_numeric_dtype(out["date"]):
        out["date"] = pd.to_datetime(out["date"], unit="s", errors="coerce")
    else:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"])
    for col, default in OPTIONAL_DEFAULTS.items():
        if col not in out.columns:
            out[col] = default
    out["text"] = out["text"].astype(str)
    out["rating"] = pd.to_numeric(out["rating"], errors="coerce")
    out["customer_tier"] = out["customer_tier"].fillna("regular").astype(str).str.lower()
    return out.reset_index(drop=True)


def load_reviews(path: str | Path) -> pd.DataFrame:
    """Load a CSV of reviews and normalise its columns."""
    return normalize_columns(pd.read_csv(path))
