"""Streamlit dashboard for the Voice of Customer Action Engine.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from voc_engine import generate_reviews, normalize_columns, run_pipeline  # noqa: E402
from voc_engine.config import ASPECTS  # noqa: E402
from voc_engine.llm import llm_available  # noqa: E402
from voc_engine.nlp import analyze  # noqa: E402
from voc_engine.report import to_markdown  # noqa: E402

st.set_page_config(page_title="VOC Action Engine", page_icon="🗣️", layout="wide")

# Status colours for priority (never reused as series colours) + categorical slots.
PRIORITY_COLORS = {"P1": "#dc3c3d", "P2": "#f18a59", "P3": "#9c9c9c"}
SERIES = ["#257de0", "#f47230", "#00b894"]
DIVERGING = [[0, "#dc3c3d"], [0.5, "#efefef"], [1, "#257de0"]]
GRID = "rgba(128,128,128,0.15)"


def style(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=13), hoverlabel=dict(font_size=13),
                      legend=dict(orientation="h", y=1.08, x=0, title=None))
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


@st.cache_data(show_spinner=False)
def sample_data() -> pd.DataFrame:
    path = ROOT / "data" / "reviews.csv"
    df = pd.read_csv(path) if path.exists() else generate_reviews()
    return normalize_columns(df)


@st.cache_data(show_spinner="Analysing feedback…")
def analyse(df: pd.DataFrame, use_llm: bool):
    return run_pipeline(df, use_llm=use_llm)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🗣️ VOC Action Engine")
st.sidebar.caption("Turn customer feedback into a prioritised action plan.")
source = st.sidebar.radio("Data source", ["Sample dataset (ready-meals brand)", "Upload CSV"])
if source == "Upload CSV":
    up = st.sidebar.file_uploader("CSV with a text column (+ optional date, rating, product…)", type="csv")
    if up is None:
        st.info("Upload a CSV to begin, or switch back to the sample dataset. "
                "Columns are auto-detected (e.g. `Text`, `Score`, `Time` from Amazon Fine Food Reviews).")
        st.stop()
    try:
        raw = normalize_columns(pd.read_csv(up))
    except ValueError as e:
        st.error(str(e))
        st.stop()
else:
    raw = sample_data()

has_llm = llm_available()
use_llm = st.sidebar.toggle("AI action briefs (Claude)", value=False, disabled=not has_llm,
                            help="Set ANTHROPIC_API_KEY to enable. Without it, the rule-based playbook is used.")
if not has_llm:
    st.sidebar.caption("ℹ️ No `ANTHROPIC_API_KEY` found — using the rule-based playbook.")

st.sidebar.markdown("### Filters")
dmin, dmax = raw["date"].min().date(), raw["date"].max().date()
date_range = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
filters = {}
for col in ["channel", "product", "region"]:
    opts = sorted(raw[col].dropna().unique())
    if len(opts) > 1:
        filters[col] = st.sidebar.multiselect(col.title(), opts, default=[])

df = raw.copy()
if isinstance(date_range, tuple) and len(date_range) == 2:
    df = df[(df["date"].dt.date >= date_range[0]) & (df["date"].dt.date <= date_range[1])]
for col, chosen in filters.items():
    if chosen:
        df = df[df[col].isin(chosen)]
if len(df) < 30:
    st.warning("Fewer than 30 reviews match these filters — widen them to get a reliable picture.")
    st.stop()

res = analyse(df, use_llm)
k = res.kpis

# ---------------------------------------------------------------- header + KPIs
st.title("Voice of Customer → Action Plan")
st.caption(f"{df['date'].min():%d %b %Y} – {df['date'].max():%d %b %Y} · "
           f"{k['reviews']:,} pieces of feedback · briefs by "
           f"{'Claude + rules' if res.llm_used else 'rule-based playbook'}")

c = st.columns(5)
c[0].metric("Feedback analysed", f"{k['reviews']:,}")
c[1].metric("Average rating", f"{k['avg_rating']:.2f} ★" if k["avg_rating"] else "n/a")
c[2].metric("Negative feedback", f"{k['pct_negative']:.0%}")
c[3].metric("P1 issues", k["p1_issues"])
c[4].metric("Emerging issues", k["emerging_issues"], help="Complaints in the last 4 weeks ≥1.5× the usual rate")

emerging = res.issues[res.issues["emerging"]]
for row in emerging.itertuples(index=False):
    st.error(f"🚨 **Emerging issue: {row.label}** — {int(row.recent_neg)} complaints in the last 4 weeks vs "
             f"~{row.baseline_neg_per_window:.0f} usual ({row.trend_ratio:.1f}×). Hotspot: {row.hotspot}.")
if k["critical_reviews"]:
    st.warning(f"⚠️ {k['critical_reviews']} reviews report a food-safety incident "
               "(mould, insects, illness, past its date, undeclared allergen). See **Close the loop**.")

tabs = st.tabs(["📋 Action plan", "📊 Issue priorities", "📈 Trends", "🔎 Evidence explorer",
                "🧩 Discovered themes", "📞 Close the loop", "🧪 Real-review check"])

# ---------------------------------------------------------------- action plan
with tabs[0]:
    st.subheader("Prioritised actions")
    st.caption("Ranked by priority score (volume, negativity, intensity, trend, severity, value at risk). "
               "Issues with ≥3 critical mentions (food safety, allergens) are always P1, whatever their volume.")
    for card in res.actions:
        icon = {"P1": "🔴", "P2": "🟠", "P3": "⚪"}[card.priority]
        title = f"{icon} {card.priority} · {card.label} — score {card.priority_score:.0f}" + (
            "  🚨 emerging" if card.emerging else "")
        with st.expander(title, expanded=card.priority == "P1" and card.rank <= 3):
            st.markdown(f"**What's happening:** {card.summary}")
            a, b = st.columns(2)
            a.markdown(f"**Owner:** {card.owner}\n\n**⚡ Quick win (this week):** {card.quick_win}")
            b.markdown(f"**🏗️ Strategic fix:** {card.strategic_fix}\n\n**📏 Measure:** {card.kpi}")
            if card.root_causes:
                st.markdown("**Root-cause hypotheses:**\n" + "\n".join(f"- {x}" for x in card.root_causes))
            if card.evidence:
                st.markdown("**Customer voice:**\n\n" + "\n\n".join(f"> “{q}”" for q in card.evidence))
            st.caption(f"Generated by: {'Claude' if card.source == 'llm' else 'rule-based playbook'}")
    st.download_button("⬇️ Download action plan (Markdown)", to_markdown(res), "action_plan.md", "text/markdown")
    st.download_button("⬇️ Download action plan (CSV)", res.actions_frame().to_csv(index=False),
                       "action_plan.csv", "text/csv")

# ---------------------------------------------------------------- priorities
with tabs[1]:
    issues = res.issues.copy()
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Priority score by issue")
        bar = issues.sort_values("priority_score")
        fig = px.bar(bar, x="priority_score", y="label", orientation="h", color="priority",
                     color_discrete_map=PRIORITY_COLORS, text="priority_score",
                     category_orders={"priority": ["P1", "P2", "P3"]},
                     hover_data={"negative_mentions": True, "negative_rate": ":.0%", "hotspot": True,
                                 "label": False})
        fig.update_traces(texttemplate="%{text:.0f}", textposition="outside", marker_line_width=0)
        fig.update_layout(xaxis_title="Priority score (0–100)", yaxis_title=None, bargap=0.35)
        fig.update_yaxes(categoryorder="array", categoryarray=list(issues["label"][::-1]))
        st.plotly_chart(style(fig, 420), use_container_width=True)
    with right:
        st.subheader("Impact matrix")
        issues["point_label"] = issues["label"].where(issues["priority"] == "P1", "")
        fig = px.scatter(issues, x="negative_mentions", y="negative_rate", size="value_at_risk",
                         color="priority", color_discrete_map=PRIORITY_COLORS, text="point_label",
                         hover_name="label",
                         category_orders={"priority": ["P1", "P2", "P3"]}, size_max=45,
                         hover_data={"hotspot": True, "trend_ratio": ":.2f", "value_at_risk": ":.0f"},
                         labels={"negative_mentions": "Complaints (volume)",
                                 "negative_rate": "Share of mentions that are negative"})
        fig.update_traces(textposition="top center", marker=dict(line=dict(width=2, color="white")))
        fig.update_yaxes(tickformat=".0%")
        fig.update_xaxes(range=[0, issues["negative_mentions"].max() * 1.15])
        st.plotly_chart(style(fig, 420), use_container_width=True)
        st.caption("Bubble size = value at risk (complaints weighted by customer tier). P1 issues labelled; "
                   "hover for the rest. Top-right = fix first.")

    st.subheader("Where sentiment breaks down: product × issue")
    m = res.mentions.copy()
    m["label"] = m["aspect"].map(lambda a: ASPECTS[a].label)
    heat = m.pivot_table(index="product", columns="label", values="aspect_sentiment", aggfunc="mean")
    fig = px.imshow(heat.round(2), color_continuous_scale=DIVERGING, zmin=-0.6, zmax=0.6, aspect="auto",
                    text_auto=".2f", labels=dict(color="Avg sentiment"))
    fig.update_xaxes(side="top", tickangle=-30, title=None)
    fig.update_yaxes(title=None)
    st.plotly_chart(style(fig, 380), use_container_width=True)

    cols = ["priority", "label", "priority_score", "mentions", "negative_mentions", "negative_rate",
            "avg_rating_when_mentioned", "trend_ratio", "critical_mentions", "hotspot", "owner"]
    st.dataframe(issues[cols], use_container_width=True, hide_index=True,
                 column_config={"negative_rate": st.column_config.NumberColumn(format="percent"),
                                "priority_score": st.column_config.NumberColumn(format="%.1f"),
                                "avg_rating_when_mentioned": st.column_config.NumberColumn("avg rating", format="%.2f"),
                                "trend_ratio": st.column_config.NumberColumn("trend (4w)", format="%.2fx")})

# ---------------------------------------------------------------- trends
with tabs[2]:
    w = res.weekly
    a, b = st.columns(2)
    with a:
        st.subheader("Average sentiment per week")
        fig = px.line(w, x="week", y="avg_sentiment", markers=True,
                      labels={"avg_sentiment": "Avg sentiment (−1 to +1)", "week": ""})
        fig.update_traces(line=dict(width=2, color=SERIES[0]), marker=dict(size=8))
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(style(fig), use_container_width=True)
    with b:
        st.subheader("Share of negative feedback per week")
        fig = px.bar(w, x="week", y="pct_negative", labels={"pct_negative": "% negative", "week": ""})
        fig.update_traces(marker_color=SERIES[0], marker_line_width=0)
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(style(fig), use_container_width=True)

    st.subheader("Weekly complaints by issue")
    default = list(res.issues["label"].head(3))
    pick = st.multiselect("Issues", sorted(res.weekly_aspects["label"].unique()), default=default,
                          max_selections=3, help="Up to 3 at once so lines stay distinguishable")
    wa = res.weekly_aspects[res.weekly_aspects["label"].isin(pick)]
    fig = px.line(wa, x="week", y="complaints", color="label", markers=True,
                  color_discrete_sequence=SERIES, category_orders={"label": pick},
                  labels={"complaints": "Complaints", "week": ""})
    fig.update_traces(line=dict(width=2), marker=dict(size=8))
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(style(fig, 380), use_container_width=True)

# ---------------------------------------------------------------- evidence
with tabs[3]:
    st.subheader("Evidence explorer")
    r = res.reviews
    c1, c2, c3 = st.columns([2, 1, 1])
    q = c1.text_input("Search text", placeholder="e.g. leaked, refund, salty")
    asp = c2.selectbox("Issue", ["All"] + [ASPECTS[a].label for a in ASPECTS])
    lab = c3.selectbox("Sentiment", ["All", "negative", "neutral", "positive"])
    view = r
    if q:
        view = view[view["clean_text"].str.contains(q, case=False, regex=False)]
    if asp != "All":
        key = next(kk for kk, v in ASPECTS.items() if v.label == asp)
        view = view[view["aspects"].map(lambda xs: key in xs)]
    if lab != "All":
        view = view[view["sentiment_label"] == lab]
    st.caption(f"{len(view):,} matching reviews")
    show = view.assign(issues=view["aspects"].map(lambda xs: ", ".join(ASPECTS[x].label for x in xs)))
    st.dataframe(show[["date", "channel", "product", "region", "rating", "sentiment", "sentiment_label",
                       "issues", "clean_text"]].sort_values("sentiment"),
                 use_container_width=True, hide_index=True,
                 column_config={"date": st.column_config.DateColumn(format="DD MMM YYYY"),
                                "sentiment": st.column_config.NumberColumn(format="%.2f"),
                                "clean_text": st.column_config.TextColumn("feedback", width="large")})

# ---------------------------------------------------------------- topics
with tabs[4]:
    st.subheader("Themes discovered in negative feedback")
    st.caption("Unsupervised TF-IDF + NMF on negative sentences. A theme that maps to no known issue is "
               "flagged as a **new theme candidate** — a cue to extend the taxonomy.")
    if res.topics.empty:
        st.info("Not enough negative feedback to model themes.")
    else:
        t = res.topics
        if t["is_new_theme"].any():
            st.warning(f"{int(t['is_new_theme'].sum())} new theme candidate(s) found.")
        st.dataframe(t, use_container_width=True, hide_index=True,
                     column_config={"share": st.column_config.NumberColumn(format="percent")})
    if res.tagging_metrics:
        m = res.tagging_metrics
        q1, q2 = st.columns(2)
        q1.metric("Aspect tagging F1 (vs labelled sample data)", f"{m['f1']:.2f}",
                  help=f"precision {m['precision']:.2f} · recall {m['recall']:.2f}")
        if res.sentiment_metrics:
            sm = res.sentiment_metrics
            q2.metric("Aspect sentiment accuracy", f"{sm['accuracy']:.2f}",
                      help=f"complaint precision {sm['complaint_precision']:.2f} · "
                           f"recall {sm['complaint_recall']:.2f} · n={sm['n']:,}")

# ---------------------------------------------------------------- close the loop
with tabs[5]:
    st.subheader("Customers who need a personal follow-up")
    st.caption("Food-safety mentions (respond within 24h) and unhappy premium customers (48h), "
               "with a suggested first reply.")
    st.dataframe(res.loop_queue, use_container_width=True, hide_index=True,
                 column_config={"clean_text": st.column_config.TextColumn("feedback", width="large"),
                                "suggested_reply": st.column_config.TextColumn(width="large")})
    st.download_button("⬇️ Download queue (CSV)", res.loop_queue.to_csv(index=False),
                       "close_the_loop_queue.csv", "text/csv")

# ---------------------------------------------------------------- accuracy on real reviews
with tabs[6]:
    st.subheader("Try one review")
    text = st.text_area("Customer review", "No flavor at all, and the cookies arrived hard as a rock. "
                        "The price was good though.", height=90)
    if text.strip():
        one, found = analyze(normalize_columns(pd.DataFrame({"text": [text]})))
        a, b = st.columns([1, 2])
        a.metric("Overall", one.loc[0, "sentiment_label"].title(), f"{one.loc[0, 'sentiment']:+.2f}", delta_color="off")
        b.dataframe(pd.DataFrame({
            "Issue": [ASPECTS[x].label for x in found["aspect"]],
            "Verdict": ["Complaint" if n else "Praise or neutral" for n in found["is_negative"]],
            "Score": found["aspect_sentiment"].round(2),
        }), hide_index=True, use_container_width=True)
    path = ROOT / "outputs" / "real_review_eval.json"
    if path.exists():
        m = json.loads(path.read_text())
        new, old, issues_test = m["sentiment"], m["sentiment_vader_only"], m["issue_tagging_test"]
        st.subheader("Accuracy on real Amazon food reviews")
        st.caption(f"{new['reviews']:,} reviews the model never saw, scored against the customer's own star rating. "
                   f"Issue tagging is scored on {issues_test['reviews']} labelled reviews.")
        c = st.columns(4)
        c[0].metric("Complaints caught", f"{new['complaints_caught']:.0%}",
                    f"{(new['complaints_caught'] - old['complaints_caught']) * 100:+.0f} pts vs VADER")
        c[1].metric("Happy vs unhappy accuracy", f"{new['accuracy']:.0%}",
                    f"{(new['accuracy'] - old['accuracy']) * 100:+.0f} pts vs VADER")
        c[2].metric("Flagged complaints that are real", f"{new['complaint_precision']:.0%}")
        c[3].metric("Issue tagging F1", f"{issues_test['f1']:.2f}")
