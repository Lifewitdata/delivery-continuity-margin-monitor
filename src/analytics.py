"""Deterministic KPI analytics. Every number in the dashboard, brief and
copilot context comes from here — the LLM never computes numbers."""
import numpy as np
import pandas as pd


def kaplan_meier(emp_month: pd.DataFrame, group_col=None):
    """Manual Kaplan-Meier on tenure months. Event = exited in that month.
    Employees still present at month 24 are censored at their last tenure."""
    last = emp_month.sort_values("month").groupby("employee_id").tail(1)
    frames = {}
    groups = [(None, last)] if group_col is None else list(last.groupby(group_col))
    for name, g in groups:
        times = np.sort(g.tenure_months.unique())
        surv, out = 1.0, []
        for t in times:
            at_risk = (g.tenure_months >= t).sum()
            events = ((g.tenure_months == t) & (g.exited == 1)).sum()
            if at_risk > 0:
                surv *= 1 - events / at_risk
            out.append({"tenure_months": t, "survival": surv, "at_risk": int(at_risk)})
        frames[name] = pd.DataFrame(out)
    return frames


def headline_kpis(emp_month, proj_month):
    exits = int(emp_month.exited.sum())
    person_years = len(emp_month) / 12
    rev = proj_month.groupby("client_region").revenue_cr.sum()
    return {
        "employees_start": int(emp_month.employee_id.nunique()),
        "employee_months": int(len(emp_month)),
        "exits_24m": exits,
        "annualised_attrition_pct": round(100 * exits / person_years, 1),
        "projects": int(proj_month.project_id.nunique()),
        "revenue_cr_24m": round(float(proj_month.revenue_cr.sum()), 1),
        "us_revenue_share_pct": round(100 * float(rev.get("US", 0) / rev.sum()), 1),
        "overall_margin_pct": round(100 * (1 - proj_month.cost_cr.sum() / proj_month.revenue_cr.sum()), 2),
        "avg_utilisation_pct": round(float(proj_month.utilisation_pct.mean()), 1),
        "avg_continuity_index": round(float(proj_month.continuity_index.mean()), 3),
        "avg_csat": round(float(proj_month.csat.mean()), 2),
    }


def attrition_drivers(emp_month):
    """Exit rate by driver bucket — descriptive, not causal."""
    df = emp_month.copy()
    df["bench_bucket"] = pd.cut(df.bench_days, [-1, 2, 6, 11, 30],
                                labels=["0-2 days", "3-6 days", "7-11 days", "12+ days"])
    df["tenure_band"] = pd.cut(df.tenure_months, [0, 12, 24, 36, 60, 999],
                               labels=["0-12m", "13-24m", "25-36m", "37-60m", "60m+"])
    out = {}
    for col in ["bench_bucket", "tenure_band", "service_line", "level", "location"]:
        g = df.groupby(col, observed=True).exited.agg(["mean", "count"])
        out[col] = {str(k): {"monthly_exit_pct": round(100 * float(v["mean"]), 2),
                             "employee_months": int(v["count"])} for k, v in g.iterrows()}
    for col in ["manager_change", "project_switch"]:
        g = df.groupby(col).exited.mean()
        out[col] = {str(int(k)): round(100 * float(v), 2) for k, v in g.items()}
    return out


def continuity_analysis(proj_month):
    df = proj_month.copy()
    df["churn_bucket"] = pd.cut(df.staffing_changes / df.team_size,
                                [-0.01, 0.02, 0.06, 0.12, 1],
                                labels=["stable <=2%", "low 2-6%", "high 6-12%", "severe >12%"])
    g = df.groupby("churn_bucket", observed=True).agg(
        project_months=("project_id", "count"), delay_days=("delay_days", "mean"),
        rework_pct=("rework_pct", "mean"), csat=("csat", "mean"),
        margin_pct=("margin_pct", "mean")).round(2)
    corr = {c: round(float(df[["staffing_changes", c]].corr().iloc[0, 1]), 3)
            for c in ["delay_days", "rework_pct", "csat", "margin_pct"]}
    return g, corr


def turnover_cost(emp_month, replacement_months=(3, 4.5, 6)):
    """Labelled-assumption sensitivity: replacement + ramp cost as months of salary."""
    exits = emp_month[emp_month.exited == 1]
    annual_salary_cr = exits.salary_lpa.sum() / 100  # LPA -> crore
    return {f"{m}_months_salary": round(float(annual_salary_cr * m / 12), 2)
            for m in replacement_months} | {"exits": int(len(exits)),
            "avg_exit_salary_lpa": round(float(exits.salary_lpa.mean()), 1)}


def margin_by_service(proj_month):
    g = proj_month.groupby("service_line").agg(
        revenue_cr=("revenue_cr", "sum"), cost_cr=("cost_cr", "sum"),
        utilisation_pct=("utilisation_pct", "mean"), bench_share_pct=("bench_share_pct", "mean"),
        continuity_index=("continuity_index", "mean"), csat=("csat", "mean"),
        rework_pct=("rework_pct", "mean"), cycle_days=("cycle_days", "mean"))
    g["margin_pct"] = 100 * (1 - g.cost_cr / g.revenue_cr)
    g["revenue_share_pct"] = 100 * g.revenue_cr / g.revenue_cr.sum()
    return g.round(2)


def forex_sensitivity(proj_month, moves=(-0.05, -0.03, 0.03, 0.05)):
    """INR move applied to US revenue only; costs assumed INR-denominated.
    Positive move = INR depreciates, US revenue worth more in rupees."""
    us_rev = float(proj_month.loc[proj_month.client_region == "US", "revenue_cr"].sum())
    total_rev = float(proj_month.revenue_cr.sum())
    total_cost = float(proj_month.cost_cr.sum())
    base_margin = 100 * (1 - total_cost / total_rev)
    rows = []
    for m in moves:
        new_rev = total_rev + us_rev * m
        rows.append({"inr_move_pct": m * 100, "revenue_cr": round(new_rev, 1),
                     "margin_pct": round(100 * (1 - total_cost / new_rev), 2),
                     "margin_change_pp": round(100 * (1 - total_cost / new_rev) - base_margin, 2)})
    return pd.DataFrame(rows)


def ai_value_comparison(proj_month):
    g = proj_month.groupby(["service_line", "ai_assisted"]).agg(
        project_months=("project_id", "count"), cycle_days=("cycle_days", "mean"),
        rework_pct=("rework_pct", "mean"), delay_days=("delay_days", "mean"),
        csat=("csat", "mean"), margin_pct=("margin_pct", "mean")).round(2)
    return g


def revenue_concentration(proj_month):
    rev = proj_month.groupby("client_region").revenue_cr.sum()
    share = (rev / rev.sum() * 100).round(1)
    hhi = float(((rev / rev.sum()) ** 2).sum())
    return share, round(hhi, 3)
