# SOIE — Store Opportunity Intelligence Engine

An AI decision-support prototype that ranks retail branches by **commercial opportunity**: a
model estimates each store's *expected* sales from its structural drivers, and the gap between
expected and actual sales — adjusted for confidence and percentile-ranked — becomes an
**Opportunity Score** that helps commercial managers prioritise where to focus field and
merchandising resources.

*Capstone Project for Sasin Connect+ · Subject: AI for Business · Group MVP (Maximum Vibe Provider).*

---

## What it is

A **single self-contained web app** (HTML + CSS + JavaScript in one file). It opens by
double-click in any modern browser and works **fully offline** — no installation, server,
API keys, or internet connection required.

The benchmark model is a **Ridge regression implemented from first principles in JavaScript**
(feature standardisation + closed-form normal equations, no external libraries), with
**LightGBM** proposed as the production primary model. **SHAP-style** contributions explain
each estimate. A separate rule-based assistant ("Ask SOIE") explains and compares results but
**never computes or changes the score**.

## Files

| File | Description |
|---|---|
| `SOIE Capstone Final ver.html` | The full decision-support tool — 10 modules (Overview, Ranking, Detail, Compare, Ask SOIE, Actions, Budget Planner, Pilot, Cost–Benefit, Governance). English / Thai. Runs on real data for 40 branches + synthetic demo for the rest. |
| `SOIE-data.html` | Focused edition: trains the benchmark on the real store-month panel with **time-based cross-validation** and reports live **MAE / WAPE / R²**. |
| `SOIE-model.js` | Standalone ML core (data prep, Ridge regression, cross-validation, SHAP) for review. Optionally runs with `node SOIE-model.js`. |
| `SOIE-model-comparison.js` | **Model selection evidence:** data preprocessing, feature engineering, chronological (rolling-origin) validation, and a comparison of five prediction approaches — mean baseline, seasonal-naive, Ridge, log-Ridge, and **log–log Ridge (selected)**. Run with `node SOIE-model-comparison.js`. |
| `SOIE-model-comparison.html` | The same comparison, runnable by **double-click** in a browser (no Node required). |
| `Brand_XYZ_Sales.csv` | Real monthly sales — 40 stores × 25 months (Jun 2024 – Jun 2026). |
| `Brand_XYZ_Traffic.csv` | Real monthly foot traffic — same stores and months. |
| `Brand_XYZ_store_month.csv` | Tidy long table (one row per store-month) used for modelling. |
| `Brand_XYZ_opportunity_ranking.csv` | Conversion-based opportunity ranking output. |
| `SOIE-BUILD-PROMPT-v2-current.txt` | The build specification (for reproducibility). |

## How to run

1. Download this folder.
2. Double-click **`SOIE Capstone Final ver.html`** (or `SOIE-data.html`). It opens in your browser.
3. If it opens in a text editor instead, right-click → **Open with → Chrome / Edge**.

No internet is needed.

## Data note

Monthly **sales and foot traffic are real** (Brand XYZ) for the 40 matched branches — marked
with a green ● badge in the tool. The remaining branches and all other feature fields
(inventory, market, competition, execution signals) are **synthetic demonstration values** and
are clearly flagged. SOIE is a decision-support prototype, **not** an employee-performance tool.

## Development note

The prototype was built using **AI-assisted coding tools (Claude / Claude Code)**. The team
defined the problem, design, features, data, and evaluation, and reviewed and validated all
generated code and outputs. The "AI" in SOIE's methodology refers to the Ridge / LightGBM
**model inside the tool** — distinct from the AI assistant used to write the code.
