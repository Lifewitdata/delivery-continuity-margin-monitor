"""Run the full deterministic pipeline: KPIs, models, charts, copilot corpus."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import analytics, models  # noqa: E402

COLORS = {"navy": "#12355B", "teal": "#0E9594", "orange": "#F2542D",
          "gold": "#F2B705", "purple": "#6C5CE7", "grey": "#8A94A6"}


def charts(emp, proj, out):
    out.mkdir(exist_ok=True)
    # hero banner
    fig, ax = plt.subplots(figsize=(12, 3.2))
    fig.patch.set_facecolor(COLORS["navy"]); ax.set_facecolor(COLORS["navy"])
    ax.axis("off")
    ax.text(0.03, 0.62, "Delivery Continuity\nand Margin Monitor", color="white",
            fontsize=30, weight="bold", va="center", transform=ax.transAxes)
    ax.text(0.03, 0.16, "Attrition risk  •  Team continuity  •  Utilisation & margin  •  AI copilot",
            color="#BFE3E2", fontsize=13, transform=ax.transAxes)
    ax.text(0.97, 0.5, "SYNTHETIC\nDATA", color=COLORS["gold"], fontsize=16, weight="bold",
            ha="right", va="center", transform=ax.transAxes)
    fig.savefig(out / "hero_banner.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor()); plt.close(fig)

    # survival by service line
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, frame in analytics.kaplan_meier(emp, "service_line").items():
        f = frame[frame.tenure_months <= 72]
        ax.plot(f.tenure_months, f.survival, label=name, linewidth=2)
    ax.set_xlabel("Tenure (months)"); ax.set_ylabel("Still with company")
    ax.set_title("Kaplan-Meier survival by service line (synthetic)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(out / "survival_by_service.png", dpi=150); plt.close(fig)

    # continuity buckets
    g, _ = analytics.continuity_analysis(proj)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    g["delay_days"].plot.bar(ax=axes[0], color=COLORS["orange"])
    axes[0].set_title("Avg delay days by staffing churn"); axes[0].tick_params(rotation=20)
    g["csat"].plot.bar(ax=axes[1], color=COLORS["teal"])
    axes[1].set_title("Avg CSAT by staffing churn"); axes[1].tick_params(rotation=20)
    axes[1].set_ylim(3.5, 4.6)
    fig.tight_layout(); fig.savefig(out / "continuity_impact.png", dpi=150); plt.close(fig)

    # margin vs bench by service
    m = analytics.margin_by_service(proj)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(m.index, m.margin_pct, color=COLORS["navy"], alpha=0.85, label="Margin %")
    ax2 = ax.twinx()
    ax2.plot(m.index, m.bench_share_pct, color=COLORS["orange"], marker="o", linewidth=2.5,
             label="Bench share %")
    ax.set_title("Margin and bench share by service line (synthetic)")
    ax.tick_params(rotation=15); fig.tight_layout()
    fig.savefig(out / "margin_bench.png", dpi=150); plt.close(fig)

    # revenue concentration
    share, _ = analytics.revenue_concentration(proj)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    share.plot.bar(ax=ax, color=[COLORS["orange"], COLORS["teal"], COLORS["gold"], COLORS["grey"]])
    ax.set_ylabel("Revenue share %"); ax.set_title("Revenue concentration by client region")
    fig.tight_layout(); fig.savefig(out / "revenue_concentration.png", dpi=150); plt.close(fig)


def kpi_summary_doc(kpis, drivers, cont_g, corr, tc, margin, forex, ai, attr, delay):
    lines = ["# Computed KPI summary (synthetic data, deterministic tables)\n"]
    lines.append("## Headline KPIs")
    lines.append(
        f"Annualised attrition is {kpis['annualised_attrition_pct']}% with {kpis['exits_24m']} exits "
        f"among {kpis['employees_start']} employees over 24 months. Overall margin is "
        f"{kpis['overall_margin_pct']}% on revenue of Rs {kpis['revenue_cr_24m']} crore. "
        f"US revenue share is {kpis['us_revenue_share_pct']}%. Average utilisation is "
        f"{kpis['avg_utilisation_pct']}%, average continuity index is {kpis['avg_continuity_index']} "
        f"and average CSAT is {kpis['avg_csat']} across {kpis['projects']} projects.\n")
    bench = drivers["bench_bucket"]
    lines.append("## Attrition drivers")
    lines.append("Monthly exit rate by bench bucket: " +
                 ", ".join(f"{k} {v['monthly_exit_pct']}%" for k, v in bench.items()) + ". "
                 "Monthly exit rate by service line: " +
                 ", ".join(f"{k} {v['monthly_exit_pct']}%" for k, v in drivers["service_line"].items()) +
                 f". Exit rate in a manager-change month is {drivers['manager_change'].get('1')}% "
                 f"versus {drivers['manager_change'].get('0')}% without. "
                 f"Exit rate in a project-switch month is {drivers['project_switch'].get('1')}% "
                 f"versus {drivers['project_switch'].get('0')}% without.\n")
    lines.append("## Attrition model performance")
    tm, lb = attr["test_metrics"], attr["logistic_baseline"]
    lines.append(
        f"Gradient boosting attrition model: ROC-AUC {tm['roc_auc']}, PR-AUC {tm['pr_auc']}, "
        f"lift at top decile {tm['lift_top_decile']}x, precision at top decile "
        f"{tm['precision_top_decile_pct']}% against a base rate of {tm['base_rate_pct']}%. "
        f"Logistic baseline ROC-AUC is {lb['roc_auc']}. Top drivers: " +
        ", ".join(k for k, _ in attr["top_drivers"][:5]) + ".\n")
    lines.append("## Continuity impact")
    lines.append("By staffing churn bucket: " + "; ".join(
        f"{idx}: delay {r.delay_days} days, rework {r.rework_pct}%, CSAT {r.csat}, margin {r.margin_pct}%"
        for idx, r in cont_g.iterrows()) +
        f". Correlations with staffing changes: delay {corr['delay_days']}, rework {corr['rework_pct']}, "
        f"CSAT {corr['csat']}, margin {corr['margin_pct']}. Association only, not causal proof.\n")
    lines.append("## Turnover cost")
    lines.append(f"Turnover cost over 24 months at 3 months salary is Rs {tc['3_months_salary']} crore, "
                 f"at 4.5 months Rs {tc['4.5_months_salary']} crore, at 6 months Rs {tc['6_months_salary']} "
                 f"crore, for {tc['exits']} exits at average salary Rs {tc['avg_exit_salary_lpa']} LPA.\n")
    lines.append("## Margin by service line")
    lines.append("; ".join(
        f"{idx}: margin {r.margin_pct}%, bench share {r.bench_share_pct}%, utilisation "
        f"{r.utilisation_pct}%, revenue share {r.revenue_share_pct}%"
        for idx, r in margin.iterrows()) + ".\n")
    lines.append("## Forex sensitivity")
    lines.append("; ".join(
        f"INR move {r.inr_move_pct:+.0f}%: margin {r.margin_pct}% ({r.margin_change_pp:+.2f} points)"
        for r in forex.itertuples()) +
        ". Costs assumed rupee-denominated, US revenue fully exposed.\n")
    lines.append("## Delay risk model")
    dm = delay["test_metrics"]
    lines.append(f"Continuity delay-risk model: ROC-AUC {dm['roc_auc']}, PR-AUC {dm['pr_auc']}, "
                 f"lift at top decile {dm['lift_top_decile']}x against base rate {dm['base_rate_pct']}%.\n")
    lines.append("## AI-assisted delivery comparison")
    lines.append("; ".join(
        f"{idx[0]} AI-assisted={idx[1]}: cycle {r.cycle_days} days, rework {r.rework_pct}%, "
        f"delay {r.delay_days} days, CSAT {r.csat}, margin {r.margin_pct}%"
        for idx, r in ai.iterrows()) +
        ". Simulated association, not proof AI caused the difference.\n")
    return "\n".join(lines)


def main():
    emp = pd.read_csv(ROOT / "data/employee_month.csv")
    proj = pd.read_csv(ROOT / "data/project_month.csv")
    kpis = analytics.headline_kpis(emp, proj)
    drivers = analytics.attrition_drivers(emp)
    cont_g, corr = analytics.continuity_analysis(proj)
    tc = analytics.turnover_cost(emp)
    margin = analytics.margin_by_service(proj)
    forex = analytics.forex_sensitivity(proj)
    ai = analytics.ai_value_comparison(proj)
    share, hhi = analytics.revenue_concentration(proj)
    attr = models.train_attrition(emp)
    delay = models.train_continuity_risk(proj)
    charts(emp, proj, ROOT / "assets")
    (ROOT / "data/kpi_summary.md").write_text(
        kpi_summary_doc(kpis, drivers, cont_g, corr, tc, margin, forex, ai, attr, delay),
        encoding="utf-8")
    out = ROOT / "outputs"; out.mkdir(exist_ok=True)
    attr["risk_list"].to_csv(out / "attrition_risk_list.csv", index=False)
    delay["risk_list"].to_csv(out / "continuity_risk_list.csv", index=False)
    metrics = {"kpis": kpis, "attrition_drivers": drivers,
               "continuity_buckets": cont_g.reset_index().to_dict("records"),
               "continuity_corr": corr, "turnover_cost_cr": tc,
               "margin_by_service": margin.reset_index().to_dict("records"),
               "forex_sensitivity": forex.to_dict("records"),
               "revenue_share_pct": {k: float(v) for k, v in share.items()}, "revenue_hhi": hhi,
               "attrition_model": {"test": attr["test_metrics"], "logistic": attr["logistic_baseline"],
                                   "top_drivers": attr["top_drivers"]},
               "delay_model": {"test": delay["test_metrics"]}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
