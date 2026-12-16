# KPI definitions

## Annualised attrition rate
Exits divided by person-years observed. Person-years are employee-months divided by 12, so people who leave part-way through the window still contribute exposure. This is the headline people-risk KPI.

## Attrition risk score
Gradient-boosting probability that an employee exits in the next 6 months, using only features known before the prediction window: bench days, utilisation, overtime, training hours, manager changes, project switches, tenure, salary, service line, level and location. Trained on a month-12 snapshot, tested on a month-18 snapshot.

## Survival curve
Kaplan-Meier estimate of the probability an employee is still with the company at each tenure month. Employees still present at month 24 are censored, not treated as leavers.

## Continuity index
One minus staffing changes divided by team size for a project-month, bounded between 0 and 1. A value of 1 means nobody changed that month; lower values mean the client team kept changing.

## Delay risk score
Gradient-boosting probability that a project's average delay exceeds 6 days next quarter, from staffing changes, continuity, utilisation, bench share, rework, CSAT, margin, team size and AI-assisted flag.

## Utilisation and bench share
Utilisation is billable time as a percentage of available time. Bench share is the non-billable share. High bench share with high attrition is the classic margin leak in IT services.

## Project margin
Revenue minus cost, divided by revenue. Cost includes delivery salaries, bench cost and replacement overhead in this simulation.

## Revenue concentration and HHI
Share of revenue by client region. The Herfindahl index sums squared regional shares; higher means revenue depends on fewer regions. US share near 83 percent means forex and US demand swings hit revenue directly.

## Forex sensitivity
Scenario table applying an INR move to US revenue only, with costs assumed rupee-denominated. INR depreciation raises rupee revenue and margin; appreciation does the reverse. It is a sensitivity, not a forecast.

## Turnover cost
Exits multiplied by an assumed replacement cost of 3, 4.5 or 6 months of salary, covering hiring, onboarding and ramp-up productivity loss. Reported as a sensitivity range because the true multiple is company-specific.

## AI-assisted delivery
Projects flagged AI-assisted are compared on cycle days, rework, delay, CSAT and margin by service line. In synthetic data this shows association by construction, not proof that AI caused the difference.
