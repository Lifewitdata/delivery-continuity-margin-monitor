"""Streamlit dashboard: Delivery Continuity and Margin Monitor (synthetic data)."""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src import analytics  # noqa: E402
from src.copilot import Copilot, weekly_brief  # noqa: E402

st.set_page_config(page_title="Delivery Continuity and Margin Monitor", layout="wide")


@st.cache_data
def load():
    emp = pd.read_csv(ROOT / "data/employee_month.csv")
    proj = pd.read_csv(ROOT / "data/project_month.csv")
    metrics = json.loads((ROOT / "outputs/metrics.json").read_text())
    risk = pd.read_csv(ROOT / "outputs/attrition_risk_list.csv")
    delay_risk = pd.read_csv(ROOT / "outputs/continuity_risk_list.csv")
    return emp, proj, metrics, risk, delay_risk


emp, proj, metrics, risk, delay_risk = load()
k = metrics["kpis"]

st.title("Delivery Continuity and Margin Monitor")
st.caption("Synthetic IT-services data calibrated to public anchors. "
           "Attrition, team continuity, utilisation, margin and revenue concentration — "
           "with ML risk models and a grounded AI copilot.")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Annualised attrition", f"{k['annualised_attrition_pct']}%")
c2.metric("Overall margin", f"{k['overall_margin_pct']}%")
c3.metric("US revenue share", f"{k['us_revenue_share_pct']}%")
c4.metric("Avg utilisation", f"{k['avg_utilisation_pct']}%")
c5.metric("Avg continuity index", f"{k['avg_continuity_index']}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Attrition risk", "Continuity risk", "Margin & forex", "AI service lines", "AI copilot"])

with tab1:
    tm = metrics["attrition_model"]["test"]
    st.write(f"Gradient boosting, temporal test: ROC-AUC **{tm['roc_auc']}**, "
             f"lift@top-decile **{tm['lift_top_decile']}x**, base rate {tm['base_rate_pct']}%. "
             "Modest by design — the model cannot see competitor offers or personal reasons.")
    st.dataframe(risk[["employee_id", "service_line", "location", "level", "tenure_months",
                       "bench_days_mean", "overtime_mean", "manager_changes_6m",
                       "project_switches_6m", "risk_score"]].head(25), use_container_width=True)
    st.image(str(ROOT / "assets/survival_by_service.png"))

with tab2:
    dm = metrics["delay_model"]["test"]
    st.write(f"Delay-risk model: ROC-AUC **{dm['roc_auc']}**, lift@top-decile "
             f"**{dm['lift_top_decile']}x**. Association, not causal proof.")
    st.dataframe(delay_risk[["project_id", "service_line", "client_region", "team_size",
                             "staffing_changes_3m", "continuity_mean", "csat_mean",
                             "risk_score"]].head(25), use_container_width=True)
    st.image(str(ROOT / "assets/continuity_impact.png"))

with tab3:
    st.dataframe(pd.DataFrame(metrics["margin_by_service"]), use_container_width=True)
    st.image(str(ROOT / "assets/margin_bench.png"))
    move = st.slider("INR move vs USD (%) — positive means rupee depreciates", -8, 8, 5)
    forex = analytics.forex_sensitivity(proj, moves=(move / 100,))
    st.write(f"At INR {move:+d}%: margin **{forex.iloc[0].margin_pct}%** "
             f"({forex.iloc[0].margin_change_pp:+.2f} points), revenue "
             f"Rs {forex.iloc[0].revenue_cr} crore. Costs assumed rupee-denominated.")
    st.image(str(ROOT / "assets/revenue_concentration.png"))

with tab4:
    st.dataframe(analytics.ai_value_comparison(proj), use_container_width=True)
    st.caption("Simulated association by construction — this shows how to measure AI value, "
               "not proof AI caused the difference.")

with tab5:
    st.write("Ask about attrition, continuity, margin, forex or AI delivery. "
             "Answers are grounded in computed KPI tables and cite sources. "
             "Set GEMINI_API_KEY or GROQ_API_KEY for the LLM layer; without a key the "
             "labelled extractive fallback answers.")
    examples = ["Which bench bucket has the highest exit rate?",
                "What happens to margin if the rupee depreciates 5 percent?",
                "How do staffing changes relate to delay and CSAT?",
                "Do AI-assisted projects have lower rework and cycle time?"]
    question = st.text_input("Your question", value=examples[0])
    st.caption("Examples: " + " | ".join(examples[1:]))
    if st.button("Ask copilot"):
        result = Copilot().ask(question)
        st.markdown(result["answer"])
        st.caption(f"Mode: {result['mode']} | Source: {result['source']} | "
                   f"Similarity: {result['similarity']}")
    if st.button("Generate weekly manager brief"):
        risk_counts = {"high_attrition_risk": int(0.1 * metrics["attrition_model"]["test"]["n"]),
                       "high_delay_risk": int((delay_risk.risk_score > 0.5).sum())}
        text, mode = weekly_brief(k, risk_counts, copilot=Copilot(), use_llm=True)
        st.markdown(text)
        st.caption(f"Brief mode: {mode}. Numbers are computed, never invented by the LLM.")
