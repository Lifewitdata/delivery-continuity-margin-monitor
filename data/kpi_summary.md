# Computed KPI summary (synthetic data, deterministic tables)

## Headline KPIs
Annualised attrition is 28.7% with 1324 exits among 3000 employees over 24 months. Overall margin is 16.72% on revenue of Rs 3337.2 crore. US revenue share is 81.9%. Average utilisation is 83.4%, average continuity index is 0.881 and average CSAT is 3.99 across 240 projects.

## Attrition drivers
Monthly exit rate by bench bucket: 0-2 days 1.17%, 3-6 days 1.86%, 7-11 days 2.45%, 12+ days 4.35%. Monthly exit rate by service line: Application Engineering 2.19%, Data and AI 2.46%, GenAI 2.93%, Quality Engineering 2.28%. Exit rate in a manager-change month is 3.71% versus 2.33% without. Exit rate in a project-switch month is 3.4% versus 2.28% without.

## Attrition model performance
Gradient boosting attrition model: ROC-AUC 0.597, PR-AUC 0.182, lift at top decile 1.61x, precision at top decile 21.2% against a base rate of 13.2%. Logistic baseline ROC-AUC is 0.593. Top drivers: tenure_months, overtime_last, bench_days_mean, overtime_mean, training_mean.

## Continuity impact
By staffing churn bucket: stable <=2%: delay 3.22 days, rework 12.51%, CSAT 4.06, margin 16.58%; low 2-6%: delay 3.99 days, rework 12.47%, CSAT 4.06, margin 16.45%; high 6-12%: delay 4.55 days, rework 13.0%, CSAT 4.02, margin 16.24%; severe >12%: delay 5.81 days, rework 14.07%, CSAT 3.92, margin 15.77%. Correlations with staffing changes: delay 0.5, rework 0.124, CSAT -0.314, margin -0.062. Association only, not causal proof.

## Turnover cost
Turnover cost over 24 months at 3 months salary is Rs 45.07 crore, at 4.5 months Rs 67.61 crore, at 6 months Rs 90.14 crore, for 1324 exits at average salary Rs 13.6 LPA.

## Margin by service line
Application Engineering: margin 14.85%, bench share 16.9%, utilisation 83.14%, revenue share 24.69%; Data and AI: margin 17.82%, bench share 16.41%, utilisation 83.6%, revenue share 33.76%; GenAI: margin 19.64%, bench share 16.74%, utilisation 83.31%, revenue share 21.85%; Quality Engineering: margin 13.96%, bench share 16.41%, utilisation 83.64%, revenue share 19.7%.

## Forex sensitivity
INR move -5%: margin 13.17% (-3.56 points); INR move -3%: margin 14.63% (-2.10 points); INR move +3%: margin 18.72% (+2.00 points); INR move +5%: margin 20.0% (+3.28 points). Costs assumed rupee-denominated, US revenue fully exposed.

## Delay risk model
Continuity delay-risk model: ROC-AUC 0.645, PR-AUC 0.378, lift at top decile 2.14x against base rate 23.3%.

## AI-assisted delivery comparison
Application Engineering AI-assisted=0: cycle 28.97 days, rework 14.03%, delay 5.15 days, CSAT 3.96, margin 14.58%; Application Engineering AI-assisted=1: cycle 24.85 days, rework 12.25%, delay 4.6 days, CSAT 4.02, margin 14.9%; Data and AI AI-assisted=0: cycle 28.68 days, rework 13.92%, delay 5.24 days, CSAT 3.97, margin 17.75%; Data and AI AI-assisted=1: cycle 23.79 days, rework 12.34%, delay 4.18 days, CSAT 4.0, margin 17.58%; GenAI AI-assisted=0: cycle 29.07 days, rework 14.32%, delay 4.75 days, CSAT 3.97, margin 19.7%; GenAI AI-assisted=1: cycle 24.02 days, rework 12.3%, delay 4.11 days, CSAT 4.02, margin 19.52%; Quality Engineering AI-assisted=0: cycle 28.5 days, rework 14.09%, delay 5.05 days, CSAT 3.98, margin 13.8%; Quality Engineering AI-assisted=1: cycle 22.69 days, rework 11.77%, delay 3.84 days, CSAT 4.04, margin 13.52%. Simulated association, not proof AI caused the difference.
