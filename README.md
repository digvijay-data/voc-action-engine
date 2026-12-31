# 🗣️ Voice of Customer (VOC) Action Engine

**Turn thousands of reviews, tickets and survey comments into a ranked action plan: what's broken, where, how badly, who owns it, and what to do this week.**

[![CI](https://github.com/digvijay-data/voc-action-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/digvijay-data/voc-action-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://voc-action-engine.streamlit.app)

> 🔗 **Live demo:** [voc-action-engine.streamlit.app](https://voc-action-engine.streamlit.app) (Streamlit Community Cloud; see [Deploy your own live demo](#deploy-your-own-live-demo))

Most "sentiment dashboards" stop at *"32% of reviews are negative"*. That number doesn't tell a team what to do. This engine goes the rest of the way:

**feedback → aspect-level sentiment → prioritised issues → owner-assigned actions → customers to call back.**

![Demo: overview, action plan, priorities, trends, evidence, close the loop](docs/images/demo.gif)

---

## Checked on real customer reviews

The dashboard sample is synthetic, so version 2 was also tested on **1,283 real Amazon food reviews** from the test split of a public benchmark. The engine saw only the text. The customer's own star rating was the answer key.

| On unseen real reviews | v1 (VADER) | v2 (trained model + VADER) |
|---|---:|---:|
| Complaints caught (1-2 star reviews) | 42% | **84%** |
| Happy vs unhappy accuracy | 72% | **90%** |
| Flagged complaints that really were complaints | 92% | **94%** |
| Issue tagging F1 (68 labelled reviews) | 0.77 | **0.84** |
| Complaint or praise per issue | 78% | **88%** |

VADER counts emotional words, so it missed complaints like *"No flavor at all"* or *"hard as a rock"*. The new model learned from about 185,000 real Amazon and Yelp reviews. It adds 0.3 MB, runs on NumPy alone and is blended 80/20 with VADER, which still covers the Hinglish words. Full numbers: [`outputs/real_review_eval.json`](outputs/real_review_eval.json).

The labelled test set is small (68 reviews, mostly about taste and price), so treat the last two rows as indicative.

### Food-safety alerts

Every food-safety alert asks someone to phone a customer within 24 hours, so a keyword isn't enough: "mold" is also a baking mould and "allergy" is mostly people happy to have found something they can eat. The engine now looks for something that happened to the customer (mould, insects, a foreign object, goods sold past their date, illness, an undeclared allergen) in a sentence that isn't praise.

| 130 real food reviews containing a safety word, 17 of them real incidents | Before | Now |
|---|---:|---:|
| Incidents found | 10 of 17 | **15 of 17** |
| Alerts that were real | 10 of 38 (26%) | **15 of 36 (42%)** |

These reviews were chosen for being tricky, and more than half of the alerts on them are still false. I kept it that way round on purpose: a wasted call costs less than a missed one. The labels were made with the help of a language model and the sample is small.

![Real-review check tab](docs/images/real_reviews.png)

---

## The business problem

A consumer brand gets thousands of reviews, support tickets and survey comments every month. The data is all there, but:

- **Nobody reads it all.** Teams skim a few angry reviews and go with their gut.
- **Averages hide the real problem.** A 3.1★ average doesn't tell you that one product's packaging started leaking last month.
- **Severe problems get lost in volume.** Five food-safety complaints matter more than 300 "too expensive" ones, but they get buried.
- **Insight doesn't turn into action.** Dashboards show percentages, but no one is told *what to do*, *who owns it* or *how to measure the fix*.

The cost is real: repeat complaints, lost repeat buyers, bad public ratings and, in food, recall or regulatory risk.

## How it solves it

The engine reads every piece of feedback and answers the questions a CX or operations head actually asks:

| Question | Answer from the engine |
|---|---|
| What are customers unhappy about? | Aspect-level sentiment across 10 issue areas, one sentence at a time |
| What should we fix first? | A 0–100 priority score, with food-safety and allergen issues always P1 |
| Is anything getting worse right now? | Emerging-issue alerts (last 4 weeks vs the usual rate) |
| Where exactly is it happening? | The product, city or channel with the highest lift for each complaint |
| Who should act, and how? | An owner team, a quick win for this week, a strategic fix and a KPI |
| Which customers need a call today? | A close-the-loop queue with suggested replies |
| Are we missing a new kind of complaint? | Unsupervised theme discovery that flags themes outside the taxonomy |

## Tech stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| Data | pandas, NumPy |
| NLP | Sentiment model trained on 185k real reviews, blended with VADER (extended with Hinglish and food vocabulary), regex aspect taxonomy, sentence-level aspect-based sentiment |
| Machine learning | scikit-learn: TF-IDF + logistic regression (sentiment), TF-IDF + NMF (topic modelling) |
| Generative AI (optional) | Anthropic Claude API (`anthropic` SDK), grounded JSON action briefs with a rule-based fallback |
| Dashboard | Streamlit + Plotly |
| Quality | pytest (43 tests), ruff, GitHub Actions CI |
| Tooling | Playwright (screenshots / demo GIF), Makefile, Streamlit Community Cloud ready |

---

## How it works: the pipeline

| Step | What happens | How |
|---|---|---|
| 1. **Ingest** | Any CSV with a text column. Date, rating, product, channel, region and customer tier are used when present, and column names are auto-detected. | `pandas` with column aliasing (works on e.g. Amazon Fine Food Reviews exports as-is) |
| 2. **Aspect-based sentiment** | Each review is split into sentences. Every sentence is tagged with issues (packaging, delivery, food safety…) and scored on its own, so *"Tastes great but the lid leaked"* counts as **+taste / −packaging**, not "neutral". | Keyword taxonomy + trained sentiment model + VADER, extended with Hinglish and food-domain vocabulary (`bekaar`, `mehenga`, `soggy`, `never arrived`…). Star rating used as a weak prior |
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
    C --> D[Sentence-level sentiment<br/>trained model + VADER + domain lexicon]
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
| Packaging leaks spike on *Dal Makhani Ready Meal* in the last ~5 weeks | ✅ Listed **first among P1s** because it is flagged **emerging** (57 complaints in 4 weeks vs ~30 usual, 1.9×), hotspot **Dal Makhani, 2.4× lift** |
| Rare but severe food-safety incidents (mould, hair, food poisoning) | ✅ Forced to **P1** despite lower volume. 121 reviews queued for 24h callback |
| Allergen / labelling mismatches | ✅ Escalated to **P1** via critical-mention rule (allergen errors are recall-class in food) |
| Ordinary background complaints on price, portion, refunds, app and support | ✅ Ranked P2, below the planted problems |

**Model quality against the generator's ground-truth labels:**

| Component | Metric |
|---|---|
| Aspect tagging | precision 0.96 · recall 0.98 · **F1 0.97** |
| Aspect-level sentiment (complaint vs. praise) | accuracy above 0.99 (n = 4,383 mentions). The generator reuses a fixed set of sentences and the vocabulary covers them, so read this as a regression test |

> ⚠️ **Honest caveat:** synthetic text is cleaner than real reviews. The numbers to trust are in [Checked on real customer reviews](#checked-on-real-customer-reviews). The *Discovered themes* tab catches complaints the keyword tagger misses, and the taxonomy in `config.py` is meant to be extended per client.

### What the final output looks like

Each run produces five files in `outputs/`:

| File | What's in it | Who uses it |
|---|---|---|
| [`action_plan.md`](outputs/action_plan.md) | Readable report: headline KPIs, ranked issue table, one action card per issue with customer quotes, themes and model quality | Leadership / weekly review |
| [`issues.csv`](outputs/issues.csv) | Every issue with its score drivers, trend, hotspot and owner | Analysts, BI tools |
| [`action_plan.csv`](outputs/action_plan.csv) | Action cards in tabular form | Jira / Trello / Sheets import |
| [`close_the_loop_queue.csv`](outputs/close_the_loop_queue.csv) | Customers to contact, with urgency and a suggested reply | Support team |
| [`topics.csv`](outputs/topics.csv) | Discovered themes and the issue each one maps to | Analysts extending the taxonomy |

Example action card from the report:

> **1. [P1] Packaging & Leakage · 🚨 emerging**  
> **What's happening:** 209 complaints (46% of 457 mentions are negative); concentrated in Dal Makhani Ready Meal (product, 2.4x); rising fast: 57 in the last 4 weeks vs ~30 usual.  
> **Owner:** Packaging / Supply Chain  
> **Quick win (this week):** Quarantine current packaging batch for Dal Makhani Ready Meal; add an extra tamper/leak seal at the packing line this week.  
> **Strategic fix:** Run a drop + temperature leak test (ISTA-style) on the container/lid supplier and qualify an alternate supplier.  
> **Measure success by:** Packaging-related complaints per 1,000 orders  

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
Analysed 3,000 reviews | avg rating 3.14 | 43% negative | 6 P1 issues | 1 emerging

Top issues:
  [P1] Packaging & Leakage        score  60.7  hotspot: Dal Makhani Ready Meal (product, 2.4x)
  [P1] Taste & Quality            score  65.5  hotspot: no single hotspot
  [P1] Delivery & Timeliness      score  61.5  hotspot: no single hotspot
  [P1] Price & Value              score  58.3  hotspot: Paneer Butter Masala Bowl (product, 1.35x)
  [P1] Freshness & Food Safety    score  55.8  hotspot: Chennai (region, 1.52x)

Aspect tagging F1 vs ground truth: 0.971
Aspect sentiment accuracy vs ground truth: 1.0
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

### Deploy your own live demo

The repo is ready for [Streamlit Community Cloud](https://share.streamlit.io) (free):

1. Push the repo to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io), click **Create app**, then **Deploy a public app from GitHub**.
3. Repository `digvijay-data/voc-action-engine`, branch `main`, main file `app/streamlit_app.py`.
4. Under **App URL**, choose `voc-action-engine` so the link matches the badge above, then click **Deploy**.
5. Optional: to enable AI briefs, add `ANTHROPIC_API_KEY = "sk-ant-..."` under **Advanced settings → Secrets**. Without it, the demo uses the rule-based playbook.

`requirements.txt` at the repo root is installed automatically, and the sample dataset ships in `data/`, so the demo works without any setup.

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

**P1** ≥ 55 *or* ≥ 3 reported food-safety incidents · **P2** ≥ 35 · **P3** otherwise. All weights, thresholds, keywords, severities, owners and playbook actions live in [`voc_engine/config.py`](voc_engine/config.py), so you can adapt the engine to a new industry (SaaS, fintech, hospitality) by editing one file.

---

## Project structure

```
voc-action-engine/
├── app/streamlit_app.py        # dashboard: action plan, priorities, trends, evidence, themes, callbacks
├── voc_engine/
│   ├── config.py               # taxonomy, lexicon, playbook, scoring weights  ← customise here
│   ├── data.py                 # CSV loader + column mapping + synthetic data generator
│   ├── sentiment_model.py      # model trained on real reviews (NumPy inference)
│   ├── real_data.py            # loaders for the public review benchmarks
│   ├── nlp.py                  # cleaning, sentence split, aspect tagging, sentiment, evaluation
│   ├── safety.py               # is this a real food-safety incident? (24h alerts)
│   ├── scoring.py              # priority score, trends, emerging issues, hotspot lift
│   ├── topics.py               # TF-IDF + NMF theme discovery
│   ├── actions.py              # action cards, evidence quotes, close-the-loop queue
│   ├── llm.py                  # optional Claude briefs with graceful fallback
│   ├── pipeline.py             # end-to-end orchestration → VOCResult
│   ├── report.py               # Markdown + CSV outputs
│   └── cli.py                  # `python -m voc_engine generate|run`
├── data/reviews.csv            # 3,000-row seeded sample dataset
├── data/real_incident_labels.csv # food-safety labels for 130 real reviews (row numbers, no text)
├── data/real_review_labels.csv # issue labels for 182 real reviews (row numbers, no text)
├── outputs/                    # sample results (report + CSVs)
├── tests/                      # 43 pytest tests (NLP, data, pipeline, LLM fallback)
├── scripts/train_sentiment.py  # retrains the sentiment model
├── scripts/evaluate_real.py    # accuracy on real reviews
├── scripts/screenshots.py      # regenerates README screenshots (Playwright)
├── scripts/demo_gif.py         # records the README demo GIF
└── .github/workflows/ci.yml    # lint + tests + CLI smoke test on every push
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q        # 43 passed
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
- The sentiment model learned from English reviews in the US market. The Hinglish patch covers common words only. A multilingual transformer would help with fully Hindi or regional-language feedback.
- Trend detection uses fixed windows. Seasonality-aware baselines (e.g. STL) would reduce false alarms around festivals and sales.
- Connectors for Play Store, Zendesk and Google Reviews APIs would replace the CSV step.

## About

Built by **Digvijay**, a food-technology graduate working in data and AI, as part of a freelance portfolio. The domain choices (HACCP-style containment, FSSAI labelling, allergen escalation, shelf-life and cold-chain root causes) come from food-industry experience.

Open to freelance work on NLP, customer analytics and dashboards. Reach out via GitHub.

## License

MIT. **Data credits:** the sentiment model is trained on the Amazon and Yelp review benchmarks of Zhang, Zhao and LeCun, *Character-level Convolutional Networks for Text Classification* (NIPS 2015), built from McAuley and Leskovec (2013) and the Yelp Dataset Challenge 2015. Their review texts are not included in this repo; `scripts/train_sentiment.py` explains how to download them.
