"""Temporal-split ML risk models. Features use only data knowable before the
prediction window — no leakage from the exit/delay period itself."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(-p)
    top = order[: max(int(0.1 * len(y)), 1)]
    lift = (y[top].mean() / y.mean()) if y.mean() > 0 else 0
    return {"n": int(len(y)), "base_rate_pct": round(100 * float(y.mean()), 1),
            "roc_auc": round(float(roc_auc_score(y, p)), 3),
            "pr_auc": round(float(average_precision_score(y, p)), 3),
            "lift_top_decile": round(float(lift), 2),
            "precision_top_decile_pct": round(100 * float(y[top].mean()), 1)}


def attrition_snapshot(emp_month, snapshot_month, horizon=6):
    """Features from the 6 months up to snapshot; label = exit in next horizon."""
    feat = emp_month[(emp_month.month > snapshot_month - 6) & (emp_month.month <= snapshot_month)]
    agg = feat.groupby("employee_id").agg(
        bench_days_mean=("bench_days", "mean"), bench_days_max=("bench_days", "max"),
        utilisation_mean=("utilisation_pct", "mean"), overtime_mean=("overtime_hours", "mean"),
        training_mean=("training_hours", "mean"), manager_changes_6m=("manager_change", "sum"),
        project_switches_6m=("project_switch", "sum"), tenure_months=("tenure_months", "max"),
        salary_lpa=("salary_lpa", "last")).reset_index()
    last = feat[feat.month == snapshot_month][
        ["employee_id", "bench_days", "overtime_hours", "utilisation_pct"]].rename(
        columns={"bench_days": "bench_days_last", "overtime_hours": "overtime_last",
                 "utilisation_pct": "utilisation_last"})
    agg = agg.merge(last, on="employee_id", how="left")
    static = emp_month[emp_month.month == snapshot_month][
        ["employee_id", "service_line", "location", "level"]]
    agg = agg.merge(static, on="employee_id", how="inner")
    # exclude anyone who already exited inside the feature window (incl. snapshot month)
    already_exited = feat[feat.exited == 1].employee_id.unique()
    agg = agg[~agg.employee_id.isin(already_exited)].reset_index(drop=True)
    future = emp_month[(emp_month.month > snapshot_month) &
                       (emp_month.month <= snapshot_month + horizon)]
    exited = future[future.exited == 1].employee_id.unique()
    agg["exit_next_6m"] = agg.employee_id.isin(exited).astype(int)
    return agg


FEATURES = ["bench_days_mean", "bench_days_max", "utilisation_mean", "overtime_mean",
            "training_mean", "manager_changes_6m", "project_switches_6m",
            "tenure_months", "salary_lpa",
            "bench_days_last", "overtime_last", "utilisation_last"]


def _design(df):
    X = pd.get_dummies(df[FEATURES + ["service_line", "level", "location"]],
                       columns=["service_line", "level", "location"], drop_first=True, dtype=float)
    return X


def train_attrition(emp_month):
    train = attrition_snapshot(emp_month, 12)
    test = attrition_snapshot(emp_month, 18)
    Xtr, Xte = _design(train), _design(test)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)
    model = HistGradientBoostingClassifier(max_iter=180, learning_rate=0.04,
                                           max_depth=2, min_samples_leaf=50,
                                           l2_regularization=1.0, random_state=42)
    model.fit(Xtr, train.exit_next_6m)
    p = model.predict_proba(Xte)[:, 1]
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    baseline.fit(Xtr, train.exit_next_6m)
    pb = baseline.predict_proba(Xte)[:, 1]
    # permutation importance on test set (small, honest driver ranking)
    from sklearn.inspection import permutation_importance
    imp = permutation_importance(model, Xte, test.exit_next_6m, n_repeats=5, random_state=42, scoring='roc_auc')
    drivers = sorted(zip(Xtr.columns, imp.importances_mean), key=lambda x: -x[1])[:8]
    test = test.assign(risk_score=np.round(p, 3))
    return {
        "model": model, "columns": list(Xtr.columns),
        "test_metrics": _metrics(test.exit_next_6m, p),
        "logistic_baseline": _metrics(test.exit_next_6m, pb),
        "top_drivers": [(str(k), round(float(v), 5)) for k, v in drivers],
        "risk_list": test.sort_values("risk_score", ascending=False).head(50),
        "scored_test": test,
    }


def project_snapshot(proj_month, snapshot_month, horizon=3):
    feat = proj_month[(proj_month.month > snapshot_month - 3) & (proj_month.month <= snapshot_month)]
    agg = feat.groupby("project_id").agg(
        staffing_changes_3m=("staffing_changes", "sum"),
        continuity_mean=("continuity_index", "mean"), utilisation_mean=("utilisation_pct", "mean"),
        bench_share_mean=("bench_share_pct", "mean"), rework_mean=("rework_pct", "mean"),
        csat_mean=("csat", "mean"), margin_mean=("margin_pct", "mean"),
        team_size=("team_size", "last"), ai_assisted=("ai_assisted", "last")).reset_index()
    static = proj_month[proj_month.month == snapshot_month][["project_id", "service_line", "client_region"]]
    agg = agg.merge(static, on="project_id", how="inner")
    future = proj_month[(proj_month.month > snapshot_month) &
                        (proj_month.month <= snapshot_month + horizon)]
    fut = future.groupby("project_id").agg(delay_mean=("delay_days", "mean"),
                                           rework_future=("rework_pct", "mean")).reset_index()
    agg = agg.merge(fut, on="project_id", how="inner")
    # label: heavy delay in next quarter (top ~quartile threshold fixed at 6 days)
    agg["delay_risk"] = (agg.delay_mean > 6).astype(int)
    return agg


P_FEATURES = ["staffing_changes_3m", "continuity_mean", "utilisation_mean", "bench_share_mean",
              "rework_mean", "csat_mean", "margin_mean", "team_size", "ai_assisted"]


def train_continuity_risk(proj_month):
    train = project_snapshot(proj_month, 15)
    test = project_snapshot(proj_month, 21)
    Xtr = pd.get_dummies(train[P_FEATURES + ["service_line", "client_region"]],
                         columns=["service_line", "client_region"], drop_first=True, dtype=float)
    Xte = pd.get_dummies(test[P_FEATURES + ["service_line", "client_region"]],
                         columns=["service_line", "client_region"], drop_first=True, dtype=float)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06,
                                           max_depth=3, random_state=42)
    model.fit(Xtr, train.delay_risk)
    p = model.predict_proba(Xte)[:, 1]
    test = test.assign(risk_score=np.round(p, 3))
    return {"model": model, "columns": list(Xtr.columns),
            "test_metrics": _metrics(test.delay_risk, p),
            "risk_list": test.sort_values("risk_score", ascending=False).head(30),
            "scored_test": test}
