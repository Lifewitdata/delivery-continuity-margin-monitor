"""Deterministic synthetic data generator.

The simulated company is fictional. Public anchors used only for calibration:
attrition near 28.6% a year, US revenue near 83%, operating margin near 16%.
No real company or employee data is used anywhere in this project.
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 20261216
ROOT = Path(__file__).resolve().parents[1]
SERVICE_LINES = ["Quality Engineering", "Data and AI", "GenAI", "Application Engineering"]
LOCATIONS = ["Chennai", "Bengaluru", "Hyderabad", "Pune", "Kochi"]
ROLES = {
    "Quality Engineering": ["QA Engineer", "Automation Engineer", "QA Lead"],
    "Data and AI": ["Data Analyst", "Data Engineer", "Data Scientist"],
    "GenAI": ["GenAI Engineer", "ML Engineer", "AI Product Analyst"],
    "Application Engineering": ["Software Engineer", "Full Stack Engineer", "Tech Lead"],
}
LEVELS = ["Junior", "Mid", "Senior", "Lead"]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n_employees=3000, n_projects=240, months=24, seed=SEED):
    rng = np.random.default_rng(seed)
    # ---------------- employees (static attributes) ----------------
    service = rng.choice(SERVICE_LINES, n_employees, p=[0.34, 0.27, 0.14, 0.25])
    location = rng.choice(LOCATIONS, n_employees, p=[0.38, 0.24, 0.18, 0.12, 0.08])
    level = rng.choice(LEVELS, n_employees, p=[0.30, 0.38, 0.22, 0.10])
    role = [rng.choice(ROLES[s]) for s in service]
    tenure_start = np.clip(rng.gamma(2.2, 16, n_employees), 1, 120).round().astype(int)
    salary_lpa = np.round(
        np.select([level == "Junior", level == "Mid", level == "Senior", level == "Lead"],
                  [6.5, 11, 18, 27])
        * np.select([service == "GenAI", service == "Data and AI"], [1.25, 1.15], default=1.0)
        * rng.lognormal(0, 0.18, n_employees), 2)
    frailty = rng.normal(0, 0.32, n_employees)
    bench_propensity = rng.gamma(2.0, 1.6, n_employees)  # persistent per employee
    overtime_propensity = rng.gamma(2.0, 3.0, n_employees)  # unobserved: keeps AUC honest
    employees = pd.DataFrame({
        "employee_id": [f"E{i:05d}" for i in range(1, n_employees + 1)],
        "service_line": service, "location": location, "level": level, "role": role,
        "tenure_months_start": tenure_start, "salary_lpa": salary_lpa,
    })

    # ---------------- employee-month panel with attrition hazard ----------------
    rows = []
    alive = np.ones(n_employees, dtype=bool)
    manager_changes = np.zeros(n_employees, dtype=int)
    project_switches = np.zeros(n_employees, dtype=int)
    bench_state = bench_propensity.copy()
    for month in range(1, months + 1):
        idx = np.where(alive)[0]
        tenure = tenure_start[idx] + month
        # bench time is sticky month to month
        bench = np.clip(0.55 * bench_state[idx] + 0.45 * bench_propensity[idx] + rng.gamma(1.3, 1.5, len(idx)), 0, 22)
        bench_state[idx] = bench
        utilisation = np.clip(97 - bench * 2.6 + rng.normal(0, 4, len(idx)), 30, 100)
        overtime = np.clip(overtime_propensity[idx] + rng.gamma(1.2, 2.5, len(idx)) + np.maximum(utilisation - 88, 0) * 0.8, 0, 45)
        training = np.clip(rng.gamma(1.6, 3.5, len(idx)), 0, 30)
        mgr_event = (rng.random(len(idx)) < 0.045).astype(int)
        switch_event = (rng.random(len(idx)) < 0.07 + bench / 220).astype(int)
        manager_changes[idx] += mgr_event
        project_switches[idx] += switch_event
        tenure_peak = np.exp(-((tenure - 24) ** 2) / (2 * 16 ** 2))
        logit = (
            -5.10
            + 0.085 * bench
            + 0.34 * mgr_event + 0.10 * np.minimum(manager_changes[idx], 4)
            + 0.30 * switch_event + 0.07 * np.minimum(project_switches[idx], 5)
            + 0.028 * overtime
            + 0.55 * tenure_peak
            + np.select([level[idx] == "Junior", level[idx] == "Lead"], [0.28, -0.30], default=0)
            + np.select([service[idx] == "GenAI", service[idx] == "Data and AI"], [0.30, 0.16], default=0)
            - 0.035 * training
            + 0.012 * np.maximum(70 - utilisation, 0)
            + frailty[idx]
        )
        hazard = sigmoid(logit)
        exited = (rng.random(len(idx)) < hazard).astype(int)
        rows.append(pd.DataFrame({
            "employee_id": employees.employee_id.values[idx], "month": month,
            "service_line": service[idx], "location": location[idx], "level": level[idx],
            "tenure_months": tenure, "bench_days": np.round(bench, 1),
            "utilisation_pct": np.round(utilisation, 1),
            "overtime_hours": np.round(overtime, 1),
            "training_hours": np.round(training, 1),
            "manager_change": mgr_event, "manager_changes_cum": manager_changes[idx],
            "project_switch": switch_event, "project_switches_cum": project_switches[idx],
            "salary_lpa": salary_lpa[idx], "exited": exited,
        }))
        alive[idx[exited == 1]] = False
    emp_month = pd.concat(rows, ignore_index=True)

    # ---------------- projects ----------------
    p_service = rng.choice(SERVICE_LINES, n_projects, p=[0.32, 0.28, 0.16, 0.24])
    region = rng.choice(["US", "Europe", "India", "Other"], n_projects, p=[0.66, 0.15, 0.12, 0.07])
    team_size = np.clip(rng.lognormal(2.0, 0.65, n_projects) *
                        np.where(region == "US", 2.6, 1.0), 4, 60).round().astype(int)
    ai_assisted = np.where(p_service == "GenAI", rng.random(n_projects) < 0.92,
                  np.where(p_service == "Data and AI", rng.random(n_projects) < 0.55,
                  np.where(p_service == "Quality Engineering", rng.random(n_projects) < 0.35,
                           rng.random(n_projects) < 0.25))).astype(int)
    billing_rate = np.round(np.select(
        [p_service == "GenAI", p_service == "Data and AI", p_service == "Quality Engineering"],
        [2850, 2450, 1750], default=2150) * rng.lognormal(0, 0.15, n_projects), 0)  # Rs/hour
    projects = pd.DataFrame({
        "project_id": [f"P{i:04d}" for i in range(1, n_projects + 1)],
        "service_line": p_service, "client_region": region,
        "location": rng.choice(LOCATIONS, n_projects, p=[0.38, 0.24, 0.18, 0.12, 0.08]),
        "team_size": team_size, "ai_assisted": ai_assisted,
        "billing_rate_rs_hr": billing_rate,
    })

    # ---------------- project-month panel ----------------
    prows = []
    base_margin = np.select([p_service == "GenAI", p_service == "Data and AI",
                             p_service == "Quality Engineering"], [0.250, 0.230, 0.190], default=0.200)
    churn_rate_state = rng.beta(2.2, 16, n_projects)
    for month in range(1, months + 1):
        churn_rate = np.clip(0.6 * churn_rate_state + 0.4 * rng.beta(2.2, 16, n_projects), 0.005, 0.30)
        churn_rate_state = churn_rate
        staffing_changes = rng.poisson(np.maximum(team_size * churn_rate, 0.05))
        continuity = np.clip(1 - staffing_changes / team_size, 0, 1)
        bench_share = np.clip(rng.beta(2.0, 14, n_projects) + churn_rate * 0.35, 0.01, 0.45)
        utilisation = np.clip(100 * (1 - bench_share) + rng.normal(0, 2.5, n_projects), 40, 100)
        delay_days = np.clip(rng.gamma(1.6, 2.2, n_projects)
                             + staffing_changes * rng.uniform(0.4, 1.1, n_projects)
                             - ai_assisted * rng.uniform(0.5, 1.6, n_projects), 0, 40)
        rework = np.clip(rng.beta(2, 24, n_projects) * 100 + churn_rate * 52
                         - ai_assisted * rng.uniform(0.8, 2.4, n_projects), 0.5, 35)
        csat = np.clip(4.55 - churn_rate * 2.6 - delay_days * 0.018 - rework * 0.012
                       + rng.normal(0, 0.16, n_projects), 2.4, 5.0)
        cycle_days = np.clip(rng.gamma(6, 4.5, n_projects) * (1 - 0.16 * ai_assisted)
                             + staffing_changes * 0.7, 5, 90)
        billable_hours = team_size * 168 * utilisation / 100
        revenue = billable_hours * billing_rate / 1e7  # Rs crore / month
        margin_pct = (base_margin * 100 - bench_share * 22 - churn_rate * 14
                      + rng.normal(0, 2.2, n_projects))
        cost = revenue * (1 - margin_pct / 100)
        prows.append(pd.DataFrame({
            "project_id": projects.project_id, "month": month,
            "service_line": p_service, "client_region": region,
            "team_size": team_size, "ai_assisted": ai_assisted,
            "staffing_changes": staffing_changes,
            "continuity_index": np.round(continuity, 3),
            "utilisation_pct": np.round(utilisation, 1),
            "bench_share_pct": np.round(bench_share * 100, 1),
            "delay_days": np.round(delay_days, 1), "rework_pct": np.round(rework, 1),
            "csat": np.round(csat, 2), "cycle_days": np.round(cycle_days, 1),
            "revenue_cr": np.round(revenue, 4), "cost_cr": np.round(cost, 4),
            "margin_pct": np.round(margin_pct, 2),
        }))
    proj_month = pd.concat(prows, ignore_index=True)
    return employees, emp_month, projects, proj_month


def main():
    employees, emp_month, projects, proj_month = generate()
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    employees.to_csv(data / "employees.csv", index=False)
    emp_month.to_csv(data / "employee_month.csv", index=False)
    projects.to_csv(data / "projects.csv", index=False)
    proj_month.to_csv(data / "project_month.csv", index=False)
    exits = int(emp_month.exited.sum())
    person_years = len(emp_month) / 12
    print(f"employees={len(employees)} employee_months={len(emp_month)} exits={exits}")
    print(f"annualised attrition={exits/person_years:.3f}")
    print(f"projects={len(projects)} project_months={len(proj_month)}")
    rev = proj_month.groupby("client_region").revenue_cr.sum()
    print("revenue share %:\n", (rev / rev.sum() * 100).round(1).to_string())
    print(f"overall margin %={100*(1-proj_month.cost_cr.sum()/proj_month.revenue_cr.sum()):.2f}")


if __name__ == "__main__":
    main()
