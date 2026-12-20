"""Unsupervised theme discovery on negative feedback (TF-IDF + NMF).

The taxonomy only finds what we already know to look for. Topic modelling on
the negative reviews surfaces themes in the customers' own words and flags
any theme that does *not* map onto an existing aspect as a "new theme
candidate" — a prompt for the analyst to extend the taxonomy.
"""

from __future__ import annotations

import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import ASPECTS
from .nlp import ASPECT_PATTERNS

EXTRA_STOPWORDS = ["order", "ordered", "food", "product", "time", "really", "just", "got", "like",
                   "did", "don", "didn", "ve", "ll", "bahut", "hai", "ka", "ki", "disappointed", "fix", "ordering",
                   "expected", "better", "happy", "overall", "recommend", "friends", "keep"]


def discover_topics(texts: pd.Series, n_topics: int = 8, n_terms: int = 8,
                    random_state: int = 0) -> pd.DataFrame:
    texts = texts.dropna().astype(str)
    if len(texts) < max(20, n_topics * 3) or texts.str.lower().nunique() < n_topics + 2:
        return pd.DataFrame(columns=["topic", "top_terms", "size", "share", "mapped_aspect",
                                     "is_new_theme", "example"])
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    vec = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS.union(EXTRA_STOPWORDS)),
                          ngram_range=(1, 2), min_df=1, max_df=0.3)
    # Fit on unique sentences so a few very frequent phrasings don't swallow the
    # model, then assign every sentence (duplicates included) to count theme size.
    unique = texts.str.lower().drop_duplicates()
    vec.fit(unique)
    X_unique = vec.transform(unique)
    n_topics = min(n_topics, X_unique.shape[1] - 1, X_unique.shape[0] - 1)
    nmf = NMF(n_components=n_topics, init="nndsvda", random_state=random_state, max_iter=600)
    nmf.fit(X_unique)
    X = vec.transform(texts.str.lower())
    W = nmf.transform(X)
    terms = vec.get_feature_names_out()
    assignment = W.argmax(axis=1)

    rows = []
    for k, comp in enumerate(nmf.components_):
        top = [terms[i] for i in comp.argsort()[::-1][:n_terms]]
        members = texts.iloc[(assignment == k).nonzero()[0]]
        joined = " ".join(top)
        hits = {a: len(p.findall(joined)) for a, p in ASPECT_PATTERNS.items()}
        best, best_hits = max(hits.items(), key=lambda kv: kv[1])
        example = ""
        if len(members):
            example = members.iloc[int(W[(assignment == k), k].argmax())]
        rows.append({
            "topic": k + 1,
            "top_terms": ", ".join(top),
            "size": int(len(members)),
            "share": round(len(members) / len(texts), 3),
            "mapped_aspect": ASPECTS[best].label if best_hits else "— (unmapped)",
            "is_new_theme": best_hits == 0,
            "example": example,
        })
    return pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)
