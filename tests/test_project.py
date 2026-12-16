import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import analytics, models  # noqa: E402
from src.copilot import Copilot, weekly_brief  # noqa: E402
from src.generate_data import generate  # noqa: E402


@pytest.fixture(scope="module")
def data():
    emp = pd.read_csv(ROOT / "data/employee_month.csv")
    proj = pd.read_csv(ROOT / "data/project_month.csv")
    return emp, proj


def test_generation_deterministic():
    a = generate(n_employees=200, n_projects=20)[1]
    b = generate(n_employees=200, n_projects=20)[1]
    pd.testing.assert_frame_equal(a, b)


def test_data_quality(data):
    emp, proj = data
    assert emp.employee_id.nunique() == 3000
    assert proj.project_id.nunique() == 240
    assert not emp.isna().any().any() and not proj.isna().any().any()
    assert emp.exited.isin([0, 1]).all()
    assert proj.continuity_index.between(0, 1).all()
    assert proj.csat.between(1, 5).all()


def test_no_rows_after_exit(data):
    emp, _ = data
    exit_month = emp[emp.exited == 1].groupby("employee_id").month.max()
    last_month = emp.groupby("employee_id").month.max()
    assert (last_month.loc[exit_month.index] == exit_month).all()


def test_kpi_reconciliation(data):
    emp, proj = data
    k = analytics.headline_kpis(emp, proj)
    assert k["exits_24m"] == int(emp.exited.sum())
    share, hhi = analytics.revenue_concentration(proj)
    assert abs(share.sum() - 100) < 0.2
    assert 0 < hhi <= 1
    margin = analytics.margin_by_service(proj)
    recomputed = 100 * (1 - margin.cost_cr.sum() / margin.revenue_cr.sum())
    assert abs(recomputed - k["overall_margin_pct"]) < 0.05


def test_attrition_near_calibration_anchor(data):
    emp, proj = data
    k = analytics.headline_kpis(emp, proj)
    assert 24 <= k["annualised_attrition_pct"] <= 34  # anchor 28.6, simulated
    assert 72 <= k["us_revenue_share_pct"] <= 90     # anchor 83, simulated


def test_kaplan_meier_monotonic(data):
    emp, _ = data
    for frame in analytics.kaplan_meier(emp, "service_line").values():
        assert frame.survival.is_monotonic_decreasing
        assert frame.survival.between(0, 1).all()


def test_forex_direction(data):
    _, proj = data
    fx = analytics.forex_sensitivity(proj)
    assert fx.iloc[0].margin_pct < fx.iloc[-1].margin_pct  # depreciation helps margin


def test_attrition_snapshot_no_leakage(data):
    emp, _ = data
    snap = models.attrition_snapshot(emp, 18)
    assert snap.employee_id.is_unique
    assert set(snap.exit_next_6m.unique()) <= {0, 1}
    # nobody in the snapshot had already exited by month 18
    exited_by_18 = emp[(emp.month <= 18) & (emp.exited == 1)].employee_id
    assert not snap.employee_id.isin(exited_by_18).any()


def test_models_beat_chance(data):
    emp, proj = data
    attr = models.train_attrition(emp)
    delay = models.train_continuity_risk(proj)
    assert attr["test_metrics"]["roc_auc"] > 0.55
    assert attr["test_metrics"]["lift_top_decile"] > 1.1
    assert delay["test_metrics"]["roc_auc"] > 0.58


def test_sql_queries_run():
    from src.run_sql import run_all
    results = run_all()
    assert len(results) == 8
    assert all(len(r) > 0 for r in results)


@pytest.fixture(scope="module")
def copilot():
    os.environ["LLM_PROVIDER"] = "extractive"
    return Copilot()


def test_copilot_grounded_answer(copilot):
    r = copilot.ask("Which bench bucket has the highest exit rate?")
    assert "kpi_summary.md" in r["answer"]
    assert r["similarity"] >= 0.10


def test_copilot_refusal(copilot):
    for q in ["What is the weather in Chennai tomorrow?", "What is the share price today?"]:
        assert copilot.ask(q)["mode"] == "refusal"


def test_provider_selection(monkeypatch):
    c = Copilot.__new__(Copilot)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert c.provider() == "extractive"
    monkeypatch.setenv("GROQ_API_KEY", "test")
    assert c.provider() == "groq"
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    assert c.provider() == "gemini"
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    assert c.provider() == "extractive"


def test_llm_failure_falls_back(copilot, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with patch.object(Copilot, "_llm_answer", side_effect=RuntimeError("down")):
        r = copilot.ask("Which bench bucket has the highest exit rate?")
    assert r["mode"].startswith("extractive")


def test_brief_numbers_preserved(data):
    emp, proj = data
    k = analytics.headline_kpis(emp, proj)
    text, mode = weekly_brief(k, {"high_attrition_risk": 198, "high_delay_risk": 12})
    assert str(k["annualised_attrition_pct"]) in text
    assert str(k["overall_margin_pct"]) in text
    assert mode.startswith("template")


def test_brief_llm_rewrite_rejected_if_numbers_change(data, copilot, monkeypatch):
    emp, proj = data
    k = analytics.headline_kpis(emp, proj)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with patch.object(Copilot, "_llm_answer", return_value="All good, margin is 99%."):
        text, mode = weekly_brief(k, {"high_attrition_risk": 1, "high_delay_risk": 1},
                                  copilot=copilot, use_llm=True)
    assert mode.startswith("template")
    assert "margin is 99" not in text


def test_metrics_file_matches_data(data):
    emp, proj = data
    metrics = json.loads((ROOT / "outputs/metrics.json").read_text())
    k = analytics.headline_kpis(emp, proj)
    assert metrics["kpis"] == k
