# 🗣️ Voice of Customer (VOC) Action Engine

**Turn thousands of reviews, tickets and survey comments into a ranked action plan: what's broken, where, how badly, who owns it, and what to do this week.**

[![CI](https://github.com/digvijay-data/voc-action-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/digvijay-data/voc-action-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Most "sentiment dashboards" stop at *"32% of reviews are negative"*. That number doesn't tell a team what to do. This engine goes the rest of the way:

**feedback → aspect-level sentiment → prioritised issues → owner-assigned actions → customers to call back.**

![Dashboard overview](docs/images/overview.png)

---

## What it does

| Step | What happens | How |
|---|---|---|
| 1. **Ingest** | Any CSV with a text column. Date, rating, product, channel, region and customer tier are used when present, and column names are auto-detected. | `pandas` with column aliasing (works on e.g. Amazon Fine Food Reviews exports as-is) |
| 2. **Aspect-based sentiment** | Each review is split into sentences. Every sentence is tagged with issues (packaging, delivery, food safety…) and scored on its own, so *"Tastes great but the lid leaked"* counts as **+taste / −packaging**, not "neutral". | Keyword taxonomy + VADER, extended with Hinglish and food-domain vocabulary (`bekaar`, `mehenga`, `soggy`, `never arrived`…). Star rating used as a weak prior |
| 3. **Prioritise** | Every issue gets a 0–100 score from six visible drivers: volume, negativity, intensity, **trend**, **severity** and **value at risk**. Anything with food-safety or allergen mentions is forced to P1. | Weighted, min-max-normalised scoring in `scoring.py`. All weights are in `config.py` |
| 4. **Detect emerging issues** | Flags issues where complaints in the last 4 weeks run ≥1.5× the usual rate. | Windowed trend ratio with smoothing |
| 5. **Find the hotspot** | Finds the product, region or channel that over-indexes on each complaint, e.g. *"Dal Makhani, 2.4× lift"*. | Lift analysis with minimum support |
| 6. **Recommend actions** | An action card per issue: summary, owner team, quick win for this week, strategic fix, KPI, and real customer quotes as evidence. | Domain playbook. **Optional:** Claude rewrites the brief, grounded in the same stats and quotes |
| 7. **Discover new themes** | Unsupervised topics in negative feedback. Any theme that maps to no known issue is flagged for the taxonomy. | TF-IDF + NMF on negative sentences |
| 8. **Close the loop** | A queue of individual customers to contact (food-safety mentions within 24h, unhappy premium customers within 48h), each with a suggested first reply. | Rules |

```mermaid
flowchart LR
    A[CSV: reviews / tickets / NPS] --> B[Normalise columns]
    B --> C[Sentence split + aspect tagging]
    C --> D[Sentence-level sentiment<br/>VADER + domain lexicon]
    D --> E[Aspect mentions]
    E --> F[Priority scoring<br/>volume · negativity · intensity<br/>trend · severity · value at risk]
    E --> G[Hotspot lift<br/>product / region / channel]
    F & G --> H[Action cards<br/>playbook or Claude]
    D --> I[NMF theme discovery]
    D --> J[Close-the-loop queue]
    H & I & J --> K[Streamlit dashboard<br/>+ Markdown / CSV reports]
```

---

## Results on the sample dataset

The repo ships a **seeded synthetic dataset** (`data/reviews.csv`, 3,000 rows) for a fictional direct-to-consumer ready-meals brand selling in six Indian cities across five channels (Play Store, App Store, website, support tickets, NPS). It's synthetic so it can be shared freely and so it can contain **known, planted business problems** to check the engine against:

| Planted story | Did the engine find it? |
|---|---|
| Packaging leaks spike on *Dal Makhani Ready Meal* in the last ~5 weeks | ✅ Ranked **#1 P1**, flagged **emerging** (57 complaints in 4 weeks vs ~30 usual, 1.9×), hotspot **Dal Makhani, 2.4× lift** |
| Rare but severe food-safety incidents (mould, hair, food poisoning) | ✅ Forced to **P1** despite lower volume. 121 reviews queued for 24h callback |
| Allergen / labelling mismatches | ✅ Escalated to **P1** via critical-mention rule (allergen errors are recall-class in food) |
| Ordinary background complaints on price, portion, refunds, app and support | ✅ Ranked P2, below the planted problems |

**Model quality against the generator's ground-truth labels:**

| Component | Metric |
|---|---|
| Aspect tagging | precision 0.96 · recall 0.98 · **F1 0.97** |
| Aspect-level sentiment (complaint vs. praise) | **accuracy 0.99** · complaint precision 1.00 · complaint recall 0.97 (n = 4,383 mentions) |

> ⚠️ **Honest caveat:** synthetic text is cleaner than real reviews, so these numbers are an upper bound. On real, messy feedback, expect the keyword tagger to miss some paraphrases. The *Discovered themes* tab exists to catch exactly those, and the taxonomy in `config.py` is meant to be extended per client.

Full generated report: [`outputs/action_plan.md`](outputs/action_plan.md). Machine-readable outputs: [`issues.csv`](outputs/issues.csv), [`action_plan.csv`](outputs/action_plan.csv), [`close_the_loop_queue.csv`](outputs/close_the_loop_queue.csv), [`topics.csv`](outputs/topics.csv).

---

## Screenshots

All screenshots are of the real running app on the sample dataset, captured with [`scripts/screenshots.py`](scripts/screenshots.py).

**1. Overview:** KPIs, an emerging-issue alert and a food-safety warning on one screen.

![Overview](docs/images/overview.png)

**2. Action plan:** each issue gets an owner, a quick win for this week, a strategic fix, a KPI and real customer quotes.

![Action plan](docs/images/action_plan.png)

**3. Issue priorities:** priority score per issue and an impact matrix (volume × negativity, bubble = value at risk).

![Issue priorities](docs/images/priorities.png)

**4. Product × issue heatmap:** shows where sentiment breaks down, plus the full scored issue table.

![Heatmap](docs/images/heatmap.png)

**5. Trends:** weekly sentiment and complaints per issue. The planted packaging spike in November is clearly visible.

![Trends](docs/images/trends.png)

**6. Evidence explorer:** search and filter every review behind the numbers (here: "leaked").

![Evidence explorer](docs/images/evidence_explorer.png)

**7. Discovered themes and model quality:** NMF topics from negative feedback, mapped to known issues, with tagging F1 and sentiment accuracy.

![Discovered themes](docs/images/themes.png)

**8. Close the loop:** customers to call back, ordered by urgency, each with a suggested first reply.

![Close the loop](docs/images/close_the_loop.png)

---|---|
| ![Priorities](docs/images/priorities.png) | ![Trends](docs/images/trends.png) |

| Discovered themes + model quality | Close-the-loop queue |
|---|---|
| ![Themes](docs/images/themes.png) | ![Close the loop](docs/images/close_the_loop.png) |

---

## Quick start

```bash
git clone https://github.com/digvijay-data/voc-action-engine.git
cd voc-action-engine
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Command line: writes the report and CSVs to outputs/
python -m voc_engine run --input data/reviews.csv --out outputs

# 2) Interactive dashboard
streamlit run app/streamlit_app.py
```

CLI output:

```text
Analysed 3,000 reviews | avg rating 3.14 | 37% negative | 5 P1 issues | 1 emerging

Top issues:
  [P1] Packaging & Leakage        score  62.1  hotspot: Dal Makhani Ready Meal (product, 2.4x)
  [P1] Delivery & Timeliness      score  61.9  hotspot: no single hotspot
  [P1] Taste & Quality            score  57.2  hotspot: no single hotspot
  [P1] Freshness & Food Safety    score  51.8  hotspot: Chennai (region, 1.56x)
  [P1] Nutrition & Labelling      score  21.7  hotspot: Dal Makhani Ready Meal (product, 1.41x)

Aspect tagging F1 vs ground truth: 0.971
Aspect sentiment accuracy vs ground truth: 0.986
```

### Use your own data

Any CSV with a text column works. Common column names are mapped automatically:

| Engine field | Recognised column names |
|---|---|
| `text` (required) | text, review, review_text, content, comment, feedback, body, verbatim |
| `date` | date, time (unix seconds OK), timestamp, created_at, review_date |
| `rating` | rating, score, stars, overall |
| `product` | product, product_id, sku, item, asin |
| `channel` / `region` / `customer_tier` | source, platform / city, location, state / tier, segment |

```bash
python -m voc_engine run --input path/to/your_export.csv --out outputs/your_brand
```

In the dashboard, choose **Upload CSV** in the sidebar. To regenerate the sample data: `python -m voc_engine generate --rows 3000 --seed 42`.

### Optional: AI-written action briefs (Claude)

Everything works offline with the rule-based playbook. If an Anthropic API key is present, P1/P2 action cards get a tailored brief from Claude: a summary, root-cause hypotheses, three owner-assigned actions and a success metric. The prompt includes only the computed stats and real customer quotes, and tells the model not to invent numbers.

```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...        # or copy .env.example
python -m voc_engine run --llm             # or switch on "AI action briefs" in the dashboard
```

If the API is unreachable, rate-limited or declines the request, the engine falls back to the playbook for that card. It never crashes. The default model is `claude-opus-5-5`; override it with `VOC_LLM_MODEL`.

---

## How the priority score works

```
score = 100 × Σ wᵢ · driverᵢ / Σ wᵢ
```

| Driver | Weight | Meaning |
|---|---|---|
| Volume | 0.30 | Share of all feedback that complains about this issue |
| Negativity | 0.20 | Share of this issue's mentions that are negative |
| Intensity | 0.10 | How strongly negative those complaints are |
| Trend | 0.15 | Complaints in the last 4 weeks vs the prior 8-week baseline (log ratio) |
| Severity | 0.15 | Business / safety severity from the taxonomy (food safety = 1.0, price = 0.3) |
| Value at risk | 0.10 | Complaints weighted by customer tier (premium 4×, regular 2×, new 1×) |

**P1** ≥ 55 *or* ≥ 3 critical mentions (mould, food poisoning, expired, allergen…) · **P2** ≥ 35 · **P3** otherwise. All weights, thresholds, keywords, severities, owners and playbook actions live in [`voc_engine/config.py`](voc_engine/config.py), so you can adapt the engine to a new industry (SaaS, fintech, hospitality) by editing one file.

---

## Project structure

```
voc-action-engine/
├── app/streamlit_app.py        # dashboard: action plan, priorities, trends, evidence, themes, callbacks
├── voc_engine/
│   ├── config.py               # taxonomy, lexicon, playbook, scoring weights  ← customise here
│   ├── data.py                 # CSV loader + column mapping + synthetic data generator
│   ├── nlp.py                  # cleaning, sentence split, aspect tagging, sentiment, evaluation
│   ├── scoring.py              # priority score, trends, emerging issues, hotspot lift
│   ├── topics.py               # TF-IDF + NMF theme discovery
│   ├── actions.py              # action cards, evidence quotes, close-the-loop queue
│   ├── llm.py                  # optional Claude briefs with graceful fallback
│   ├── pipeline.py             # end-to-end orchestration → VOCResult
│   ├── report.py               # Markdown + CSV outputs
│   └── cli.py                  # `python -m voc_engine generate|run`
├── data/reviews.csv            # 3,000-row seeded sample dataset
├── outputs/                    # sample results (report + CSVs)
├── tests/                      # 27 pytest tests (NLP, data, pipeline, LLM fallback)
├── scripts/screenshots.py      # regenerates README screenshots (Playwright)
└── .github/workflows/ci.yml    # lint + tests + CLI smoke test on every push
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q        # 27 passed
ruff check .
```

The tests check, among other things, that the planted packaging spike is detected as an emerging P1 with the right hotspot, that food-safety issues are always P1, that mixed reviews get split sentiment, that Amazon-style exports load without changes, and that the LLM path parses responses and falls back cleanly on errors or refusals (with a mocked client, so no network is needed).

## Where this is useful

- **D2C / FMCG / food brands:** catch packaging, quality-control or food-safety problems from reviews before they become a recall or go viral.
- **CX and support leaders:** a weekly "top 5 things to fix" with owners and KPIs, instead of a word cloud.
- **Product managers:** quantify which app or checkout pain points cost the most customer goodwill.
- **Agencies and consultants:** a repeatable VOC audit you can run on a client's export in minutes.

## Limitations and next steps

- Keyword-based aspect tagging is transparent and fast, but it misses paraphrases. Next step: zero-shot or fine-tuned aspect classification, kept behind the same interface.
- VADER is English-first. The Hinglish patch covers common words only. A multilingual transformer would help with fully Hindi or regional-language feedback.
- Trend detection uses fixed windows. Seasonality-aware baselines (e.g. STL) would reduce false alarms around festivals and sales.
- Connectors for Play Store, Zendesk and Google Reviews APIs would replace the CSV step.

## About

Built by **Digvijay**, a food-technology graduate working in data and AI, as part of a freelance portfolio. The domain choices (HACCP-style containment, FSSAI labelling, allergen escalation, shelf-life and cold-chain root causes) come from food-industry experience.

Open to freelance work on NLP, customer analytics and dashboards. Reach out via GitHub.

License: MIT
