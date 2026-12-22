"""Domain configuration: aspect taxonomy, action playbook and scoring weights.

Everything that a business user might want to tune lives here, so the
pipeline code itself stays generic. The defaults target a direct-to-consumer
packaged-food / ready-meals brand, but the taxonomy can be swapped for any
industry by editing ``ASPECTS`` and ``PLAYBOOK``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Aspect:
    key: str
    label: str
    keywords: tuple[str, ...]
    severity: float  # 0-1, business/safety severity of a complaint on this aspect
    owner: str


ASPECTS: dict[str, Aspect] = {
    a.key: a
    for a in [
        Aspect(
            "delivery",
            "Delivery & Timeliness",
            ("late", "delay", "delayed", "delivery", "delivered", "courier", "on time",
             "eta", "never arrived", "not arrived", "took ages", "dispatch", "shipping"),
            0.5,
            "Logistics",
        ),
        Aspect(
            "packaging",
            "Packaging & Leakage",
            ("packaging", "poorly packed", "badly packed", "well packed", "packed well", "leak", "leaked", "leaking", "spilled", "spill",
             "seal", "sealed", "container", "lid", "box was", "crushed", "dented", "pouch"),
            0.6,
            "Packaging / Supply Chain",
        ),
        Aspect(
            "taste",
            "Taste & Quality",
            ("taste", "tasty", "flavour", "flavor", "bland", "delicious", "salty",
             "spicy", "texture", "soggy", "authentic", "yummy", "swad", "stale taste", "tasting",
             "tasteless", "flavorful", "flavourful", "flavored", "flavoured", "aftertaste", "bitter",
             "too sweet", "chewy", "crispy", "inedible", "yuck", "gross", "disgusting", "rubbery"),
            0.4,
            "Product / R&D",
        ),
        Aspect(
            "food_safety",
            "Freshness & Food Safety",
            ("expired", "expiry", "best before", "spoiled", "spoilt", "smells bad", "smelled bad", "bad smell",
             "smelled sour", "smells off", "smelled off", "rotten", "smell of", "stale", "went bad", "gone bad",
             "mould", "mold", "fungus", "hair", "foreign", "insect", "stomach",
             "food poisoning", "sick", "vomit", "diarrhea", "diarrhoea", "rancid", "gone sour", "turned sour",
             "fresh", "freshness", "seemed old", "were old", "mishandled"),
            1.0,
            "Quality Assurance (QA)",
        ),
        Aspect(
            "price",
            "Price & Value",
            ("price", "expensive", "overpriced", "costly", "value for money", "worth the price", "worth the money", "not worth", "pricey", "inexpensive",
             "cheaper", "good price", "waste of money",
             "cheap", "affordable", "discount", "offer", "mehenga", "paisa"),
            0.3,
            "Pricing / Marketing",
        ),
        Aspect(
            "portion",
            "Portion Size",
            ("portion", "quantity", "too small", "very small", "smaller", "small portion", "small pack", "tiny", "grams", "half empty", "filling",
             "serving", "too little", "kam quantity"),
            0.35,
            "Product / R&D",
        ),
        Aspect(
            "support",
            "Customer Support",
            ("support", "customer care", "customer service", "agent", "chat", "call",
             "response", "responded", "helpful", "rude", "ticket", "escalated", "escalation", "no reply"),
            0.5,
            "Customer Experience (CX)",
        ),
        Aspect(
            "app",
            "App & Checkout",
            ("app", "checkout", "payment", "crash", "crashed", "login", "otp", "upi",
             "website", "coupon", "cart", "bug", "glitch", "slow app"),
            0.45,
            "Tech / Product",
        ),
        Aspect(
            "refund",
            "Refunds & Returns",
            ("refund", "refunded", "return", "replacement", "money back", "credited",
             "reimburse", "cancel", "cancellation", "chargeback"),
            0.7,
            "Finance / CX",
        ),
        Aspect(
            "labelling",
            "Nutrition & Labelling",
            ("label", "labelling", "labeling", "ingredient", "ingredients", "allergen",
             "allergy", "nutrition", "calorie", "calories", "protein", "sugar",
             "preservative", "fssai", "vegan", "gluten", "sodium", "msg", "corn syrup", "artificial",
             "all natural", "not as described"),
            0.65,
            "Regulatory / QA",
        ),
    ]
}

# Words that on their own escalate a review to "critical" (food safety / legal).
CRITICAL_TERMS: tuple[str, ...] = (
    "food poisoning", "vomit", "hospital", "insect", "mould", "mold", "fungus",
    "hair in", "foreign object", "allergic reaction", "allergy", "expired", "consumer court",
)

# Hinglish / domain words VADER doesn't know. Values use VADER's -4..+4 scale.
LEXICON_PATCH: dict[str, float] = {
    "bekaar": -2.5, "bakwas": -3.0, "ghatiya": -3.0, "mehenga": -1.2, "kharab": -2.3,
    "accha": 2.0, "achha": 2.0, "badhiya": 2.5, "mast": 2.2, "swad": 1.5,
    "zabardast": 3.0, "leaked": -2.0, "leaking": -2.0, "soggy": -1.8, "stale": -2.0,
    "spoiled": -2.8, "spoilt": -2.8, "rancid": -3.0, "bland": -1.5, "expired": -2.5,
    "overpriced": -2.0, "crushed": -1.5, "mould": -3.0, "mold": -3.0, "undercooked": -2.2,
    "polite": 1.8, "smooth": 1.5, "generous": 1.8, "neat": 1.5, "quick": 1.2, "quickly": 1.0,
    "delayed": -1.8, "late": -1.2, "postponing": -1.5, "crashed": -2.0, "deducted": -1.0,
    "refused": -1.8, "missing": -1.2, "tiny": -1.0, "rubbery": -1.5, "misleading": -2.0,
    "burst": -1.5, "spilled": -1.5, "filling": 1.0, "expensive": -1.3, "buggy": -1.5,
    "failed": -1.8, "rude": -2.0, "disgusting": -3.0,
}

# Multi-word expressions VADER can't score token-by-token, as compound-scale nudges (-1..1).
PHRASE_SENTIMENT: dict[str, float] = {
    "never arrived": -0.6, "not arrived": -0.6, "never came": -0.6, "never comes": -0.5,
    "no reply": -0.5, "no response": -0.5, "never responded": -0.6, "still waiting": -0.5,
    "took ages": -0.5, "half empty": -0.5, "too little": -0.4, "not worth": -0.5,
    "on time": 0.4, "value for money": 0.5, "worth it": 0.5, "before the eta": 0.4,
    "same day": 0.3, "within a day": 0.4, "without any hassle": 0.5, "too salty": -0.5,
    "tasted fresh": 0.9, "no preservative": 0.5, "already crossed": -0.8,
}


@dataclass(frozen=True)
class Play:
    quick_win: str
    strategic: str
    kpi: str


# Default "what to do about it" playbook per aspect. ``{hotspot}`` is filled
# with the segment that over-indexes most on the complaint.
PLAYBOOK: dict[str, Play] = {
    "delivery": Play(
        "Audit late orders from {hotspot}; add proactive delay SMS/WhatsApp with revised ETA.",
        "Renegotiate SLA with the worst-performing courier partner and add a second carrier for the affected pin codes.",
        "On-time delivery rate (target >= 95%)",
    ),
    "packaging": Play(
        "Quarantine current packaging batch for {hotspot}; add an extra tamper/leak seal at the packing line this week.",
        "Run a drop + temperature leak test (ISTA-style) on the container/lid supplier and qualify an alternate supplier.",
        "Packaging-related complaints per 1,000 orders",
    ),
    "taste": Play(
        "Pull retained samples for {hotspot} and run a sensory panel against the gold standard.",
        "Tighten recipe SOP and incoming raw-material specs; add a per-batch taste sign-off.",
        "Average rating mentioning taste (target >= 4.2)",
    ),
    "food_safety": Play(
        "Open a QA incident for {hotspot}: hold suspect lots, test retained samples, and contact affected customers within 24h.",
        "Root-cause via HACCP review (CCP logs, cold chain, shelf-life validation); consider recall readiness drill.",
        "Food-safety complaints (target: zero) and time-to-containment",
    ),
    "price": Play(
        "Bundle or pack-size offer for {hotspot} to improve perceived value without a list-price cut.",
        "Price-value study vs competitors; communicate ingredient quality to justify premium.",
        "Share of reviews saying 'worth it' vs 'overpriced'",
    ),
    "portion": Play(
        "Check fill weights on the {hotspot} line against declared net quantity.",
        "Re-evaluate pack size/price architecture; show grams per serving clearly on PDP and pack.",
        "Portion complaints per 1,000 orders; fill-weight variance",
    ),
    "support": Play(
        "Clear the open-ticket backlog for {hotspot}; add canned responses for the top 5 issue types.",
        "Introduce first-response SLA (< 2h) with escalation matrix and weekly CSAT review.",
        "First response time, CSAT on support interactions",
    ),
    "app": Play(
        "Reproduce and hot-fix the top checkout/payment error seen on {hotspot}.",
        "Add payment-failure monitoring and automatic retry; track funnel drop-off per step.",
        "Checkout conversion rate, payment failure rate",
    ),
    "refund": Play(
        "Auto-approve refunds below a threshold for {hotspot} and notify customers of status.",
        "Automate refund workflow end-to-end with a < 48h SLA and status tracking in-app.",
        "Refund turnaround time (target < 48h)",
    ),
    "labelling": Play(
        "Verify label artwork for {hotspot} against the formulation and FSSAI requirements; fix allergen call-outs.",
        "Add a regulatory label review gate to the artwork change process.",
        "Labelling complaints; label non-conformities found in audit",
    ),
}


@dataclass(frozen=True)
class ScoringWeights:
    volume: float = 0.30
    negativity: float = 0.20
    intensity: float = 0.10
    trend: float = 0.15
    severity: float = 0.15
    value_at_risk: float = 0.10
    p1_threshold: float = 55.0
    p2_threshold: float = 35.0
    recent_days: int = 28
    baseline_days: int = 56
    emerging_ratio: float = 1.5
    emerging_min_count: int = 8


CUSTOMER_TIER_VALUE: dict[str, float] = {"new": 1.0, "regular": 2.0, "premium": 4.0}


@dataclass
class Settings:
    weights: ScoringWeights = field(default_factory=ScoringWeights)
    negative_threshold: float = -0.05
    positive_threshold: float = 0.05
    n_topics: int = 10
    evidence_per_aspect: int = 3
