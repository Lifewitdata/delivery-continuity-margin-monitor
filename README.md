![Delivery Continuity and Margin Monitor](assets/hero_banner.png)

# Delivery Continuity and Margin Monitor for IT Services

> An IT services company growing into Data and AI work loses money quietly — people leave mid-project, client teams keep changing, bench time grows, and most revenue comes from one region. This monitor flags attrition, continuity, utilisation/margin and revenue-concentration risks early, with ML prediction and a grounded AI copilot.

**All data is synthetic.** The simulated company is fictional. Public figures were used only as calibration anchors: ICRA's September 2026 rating rationale for Indium Software reports attrition of 28.6% in FY2026, US revenue of 83% in FY2026 and operating margin of 16.4% in FY2026; Clutch reviews note clients want improved reporting and staffing continuity. Nothing here is any real company's internal data.

## KPI cards (simulated, 24 months)

| Annualised attrition | Overall margin | US revenue share | Avg utilisation | Continuity index | CSAT |
|---|---|---|---|---|---|
| **28.7%** | **16.72%** | **81.9%** | **83.4%** | **0.881** | **3.99** |

3,000 employees · 55,281 employee-months · 1,324 exits · 240 client projects · Rs 3,337 crore simulated revenue.

## What the analysis found

- **Bench time is the loudest early warning.** Monthly exit rate rises from 1.17% at 0–2 bench days to **4.35% at 12+ bench days**. Exit rate is 3.71% in a manager-change month vs 2.33% without, and 3.40% in a project-switch month vs 2.28% without.
- **Attrition model (temporal test, no leakage):** gradient boosting ROC-AUC **0.597**, PR-AUC 0.182, lift@top-decile **1.61x** (precision 21.2% vs 13.2% base rate); logistic baseline ROC-AUC 0.593. Modest by design — the model cannot see competitor offers or personal reasons. Top drivers: tenure, training hours, overtime, bench days, manager changes.
- **Continuity is a client-trust KPI.** Severe staffing churn (>12% of team in a month) projects average **5.81 delay days and CSAT 3.92**, vs 3.22 days and CSAT 4.06 for stable teams. Correlation of staffing changes with delay is 0.50, with CSAT −0.31. Association, not causal proof.
- **Delay-risk model:** ROC-AUC **0.645**, lift@top-decile **2.14x** (50.0% precision vs 23.3% base rate) for heavy delay next quarter.
- **Turnover cost sensitivity:** Rs **45.1 / 67.6 / 90.1 crore** over 24 months at 3 / 4.5 / 6 months of salary per exit — a range, not false precision.
- **Margin leak by service line:** GenAI **19.64%** and Data and AI **17.82%** margin vs Quality Engineering **13.96%** and Application Engineering 14.85%. Mix shift toward Data/AI work lifts blended margin.
- **Forex exposure:** with 81.9% US revenue, a 5% rupee appreciation cuts simulated margin to **13.17%** (−3.56 points); 5% depreciation lifts it to 20.00%. Costs assumed rupee-denominated — an upper-bound sensitivity.
- **AI-assisted delivery:** shorter cycle time and less rework in every service line in simulation (for example Quality Engineering cycle 22.7 vs 28.5 days). Simulated association by construction — the value is the measurement framework, not a causal claim.

![Survival by service line](assets/survival_by_service.png)
![Continuity impact](assets/continuity_impact.png)
![Margin and bench](assets/margin_bench.png)
![Revenue concentration](assets/revenue_concentration.png)

## AI layer

Three layers, numbers always computed deterministically — the LLM never invents a number:

1. **ML prediction** — attrition risk list and project delay-risk list, temporal splits, honest metrics.
2. **Grounded copilot** — TF-IDF retrieval over KPI definitions + computed KPI summary; answers cite `[Source: ...]`, refuse out-of-scope questions before any LLM call, and fall back to a labelled extractive answer with no key or on API failure. Gemini (`gemini-2.5-flash`) primary, Groq (`openai/gpt-oss-20b`, 120b fallback only on 404) alternative, switch with `LLM_PROVIDER=gemini|groq|extractive`. Keys only from environment variables.
3. **Weekly manager brief** — computed numbers injected into a template; optional LLM rewrite is accepted only if every number survives unchanged.

Copilot evaluation (extractive mode, 24 questions): **retrieval@1 90%, source accuracy 90%, refusal accuracy 100%**. Live LLM evaluation runs on your machine with your key: `python -m src.evaluate_copilot --mode llm`. No live LLM result is claimed here.

Example questions: *"Which bench bucket has the highest exit rate?"* · *"What happens to margin if the rupee depreciates 5 percent?"* · *"How do staffing changes relate to delay and CSAT?"*

## Architecture

```mermaid
flowchart LR
    A[Synthetic data generator<br/>seeded, calibrated] --> B[Employee-month<br/>55,281 rows]
    A --> C[Project-month<br/>5,760 rows]
    B --> D[Deterministic analytics<br/>KPIs, Kaplan-Meier, margin, forex]
    C --> D
    B --> E[ML risk models<br/>temporal split]
    C --> E
    D --> F[Computed KPI summary]
    F --> G[Grounded copilot<br/>Gemini / Groq / extractive]
    D --> H[Streamlit dashboard]
    E --> H
    G --> H
```

## How to run

```bash
pip install -r requirements.txt
python -m src.generate_data        # regenerate synthetic CSVs (seeded)
python -m src.run_pipeline         # KPIs, models, charts, metrics.json
python -m src.run_sql              # 8 SQL queries on SQLite
python -m src.evaluate_copilot     # extractive copilot evaluation
pytest -q                          # test suite
streamlit run app.py               # dashboard
```

Notebook: `delivery_continuity_margin_monitor.ipynb` — 66 cells, standalone, runs top to bottom in VS Code.

For the live LLM layer, copy `.env.example` to `.env` on your own machine and set `GEMINI_API_KEY` (or `GROQ_API_KEY`). Never commit `.env`.

## Project structure

- `src/generate_data.py` — seeded synthetic data, calibration anchors documented
- `src/analytics.py` — KPIs, Kaplan-Meier, continuity, turnover cost, margin, forex, AI comparison
- `src/models.py` — temporal-split attrition and delay-risk models
- `src/copilot.py` — grounded retrieval, provider switch, refusal, weekly brief
- `src/run_pipeline.py`, `src/run_sql.py`, `src/evaluate_copilot.py`
- `sql/analysis_queries.sql` — 8 queries: rolling attrition, ranked risk, continuity buckets, margin leak, concentration, AI comparison
- `docs/` — KPI definitions, data dictionary, assumptions and limits
- `tests/` — data quality, reconciliation, leakage, model, SQL and copilot tests

## Limits

Synthetic data throughout; associations are not causal proof; attrition AUC is modest because real drivers are partly unobservable; turnover-cost and forex tables are labelled sensitivities. Full detail in `docs/assumptions_and_limits.md`.

## Interview talking points

- Why temporal splits and pre-window features prevent leakage in attrition modelling
- Why lift@top-decile matters more than accuracy for a retention risk list
- Continuity index design and why association is not causation
- How the copilot stays grounded: retrieval, citations, refusal, number-preservation check on the brief
- What changes with real HRIS/project data: definitions, consent, fairness checks before any individual-level use
