-- Delivery Continuity and Margin Monitor: SQL analysis (SQLite / DuckDB compatible)
-- Tables: employee_month, project_month (loaded from data/*.csv)

-- 1. Monthly attrition rate with 3-month rolling average (window function)
WITH monthly AS (
    SELECT month,
           COUNT(*) AS active_employees,
           SUM(exited) AS exits,
           100.0 * SUM(exited) / COUNT(*) AS exit_rate_pct
    FROM employee_month
    GROUP BY month
)
SELECT month, active_employees, exits,
       ROUND(exit_rate_pct, 2) AS exit_rate_pct,
       ROUND(AVG(exit_rate_pct) OVER (ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2)
           AS rolling_3m_exit_rate_pct
FROM monthly
ORDER BY month;

-- 2. Attrition by service line and level, ranked within service line
SELECT service_line, level,
       COUNT(*) AS employee_months,
       SUM(exited) AS exits,
       ROUND(100.0 * SUM(exited) / COUNT(*), 2) AS monthly_exit_pct,
       RANK() OVER (PARTITION BY service_line
                    ORDER BY 100.0 * SUM(exited) / COUNT(*) DESC) AS risk_rank_in_service
FROM employee_month
GROUP BY service_line, level
ORDER BY service_line, risk_rank_in_service;

-- 3. Bench-heavy employees: last 6 months bench vs exit in same window (descriptive)
WITH recent AS (
    SELECT employee_id,
           AVG(bench_days) AS avg_bench_days,
           SUM(manager_change) AS manager_changes,
           SUM(project_switch) AS project_switches,
           MAX(exited) AS exited
    FROM employee_month
    WHERE month > 18
    GROUP BY employee_id
)
SELECT CASE WHEN avg_bench_days >= 10 THEN 'bench 10+ days'
            WHEN avg_bench_days >= 6 THEN 'bench 6-10 days'
            ELSE 'bench under 6 days' END AS bench_segment,
       COUNT(*) AS employees,
       ROUND(100.0 * AVG(exited), 1) AS exit_pct_6m
FROM recent
GROUP BY bench_segment
ORDER BY exit_pct_6m DESC;

-- 4. Continuity impact: staffing churn bucket vs delay, rework, CSAT, margin
SELECT CASE WHEN 1.0 * staffing_changes / team_size <= 0.02 THEN 'stable <=2%'
            WHEN 1.0 * staffing_changes / team_size <= 0.06 THEN 'low 2-6%'
            WHEN 1.0 * staffing_changes / team_size <= 0.12 THEN 'high 6-12%'
            ELSE 'severe >12%' END AS churn_bucket,
       COUNT(*) AS project_months,
       ROUND(AVG(delay_days), 2) AS avg_delay_days,
       ROUND(AVG(rework_pct), 2) AS avg_rework_pct,
       ROUND(AVG(csat), 2) AS avg_csat,
       ROUND(AVG(margin_pct), 2) AS avg_margin_pct
FROM project_month
GROUP BY churn_bucket
ORDER BY avg_delay_days;

-- 5. Margin leak by service line with revenue share (window total)
SELECT service_line,
       ROUND(SUM(revenue_cr), 1) AS revenue_cr,
       ROUND(100.0 * SUM(revenue_cr) / SUM(SUM(revenue_cr)) OVER (), 1) AS revenue_share_pct,
       ROUND(100.0 * (1 - SUM(cost_cr) / SUM(revenue_cr)), 2) AS margin_pct,
       ROUND(AVG(bench_share_pct), 1) AS avg_bench_share_pct,
       ROUND(AVG(utilisation_pct), 1) AS avg_utilisation_pct
FROM project_month
GROUP BY service_line
ORDER BY margin_pct DESC;

-- 6. Revenue concentration by region with cumulative share
WITH region_rev AS (
    SELECT client_region, SUM(revenue_cr) AS revenue_cr
    FROM project_month GROUP BY client_region
)
SELECT client_region,
       ROUND(revenue_cr, 1) AS revenue_cr,
       ROUND(100.0 * revenue_cr / SUM(revenue_cr) OVER (), 1) AS share_pct,
       ROUND(100.0 * SUM(revenue_cr) OVER (ORDER BY revenue_cr DESC)
             / SUM(revenue_cr) OVER (), 1) AS cumulative_share_pct
FROM region_rev
ORDER BY revenue_cr DESC;

-- 7. Projects with worst continuity in latest quarter, joined to project master
SELECT p.project_id, p.service_line, p.client_region, p.team_size,
       SUM(pm.staffing_changes) AS staffing_changes_q,
       ROUND(AVG(pm.continuity_index), 3) AS avg_continuity,
       ROUND(AVG(pm.delay_days), 1) AS avg_delay_days,
       ROUND(AVG(pm.csat), 2) AS avg_csat
FROM project_month pm
JOIN projects p ON p.project_id = pm.project_id
WHERE pm.month > 21
GROUP BY p.project_id, p.service_line, p.client_region, p.team_size
ORDER BY avg_continuity ASC
LIMIT 15;

-- 8. AI-assisted vs not, by service line
SELECT service_line, ai_assisted,
       COUNT(*) AS project_months,
       ROUND(AVG(cycle_days), 1) AS avg_cycle_days,
       ROUND(AVG(rework_pct), 1) AS avg_rework_pct,
       ROUND(AVG(delay_days), 1) AS avg_delay_days,
       ROUND(AVG(margin_pct), 2) AS avg_margin_pct
FROM project_month
GROUP BY service_line, ai_assisted
ORDER BY service_line, ai_assisted;
