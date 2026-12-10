"""Agent 03: workforce plan health check.

Problem: the personnel plan drifts from the HR system. New hires are missing,
leavers stay in the plan, salaries are out of date, and to-be-hired (TBH)
roles keep start dates that already passed. Nobody notices until the forecast
is wrong.

What the agent does:
  1. Load the HR worker export and the planning personnel sheet.
  2. Join on Worker ID and check each known failure type.
  3. Check open TBH roles for start dates in the past.
  4. Put a monthly cost on each issue so the list can be sorted by impact.
  5. Write an action list (LLM rewrite optional).

Run:  python agent.py
HR columns:   Worker_ID, Name, Cost_Center, Status, Annual_Salary, Hire_Date, Term_Date
Plan columns: Worker_ID, Name, Cost_Center, Annual_Salary, Start_Date, Type (Existing/TBH)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.llm import numbers_match, rewrite  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "outputs")
AS_OF = pd.Timestamp("2026-07-01")
SALARY_TOLERANCE = 0.02


def synthetic_data(seed=5, n=220):
    rng = np.random.default_rng(seed)
    ccs = ["CC100 Sales", "CC200 Engineering", "CC300 Finance", "CC500 Support"]
    hr = pd.DataFrame({
        "Worker_ID": [f"W{1000 + i}" for i in range(n)],
        "Name": [f"Worker {i}" for i in range(n)],
        "Cost_Center": rng.choice(ccs, n),
        "Status": "Active",
        "Annual_Salary": np.round(rng.normal(1_800_000, 450_000, n), -3),
        "Hire_Date": pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 2000, n), "D"),
        "Term_Date": pd.NaT,
    })
    plan = hr[["Worker_ID", "Name", "Cost_Center", "Annual_Salary"]].copy()
    plan["Start_Date"] = hr.Hire_Date
    plan["Type"] = "Existing"
    # planted drift
    new = hr.sample(6, random_state=1).index
    hr.loc[new, "Hire_Date"] = pd.Timestamp("2026-06-15")
    plan = plan.drop(new)                                         # new hires missing from plan
    leavers = hr.drop(new).sample(5, random_state=2).index
    hr.loc[leavers, ["Status", "Term_Date"]] = ["Terminated", pd.Timestamp("2026-05-31")]
    merit = plan.sample(10, random_state=3).index
    hr.loc[merit, "Annual_Salary"] = (hr.loc[merit, "Annual_Salary"] * 1.08).round(-3)
    moved = plan.drop(merit).sample(4, random_state=4).index
    hr.loc[moved, "Cost_Center"] = "CC300 Finance"
    tbh = pd.DataFrame({
        "Worker_ID": [f"TBH{i}" for i in range(8)], "Name": "Open role",
        "Cost_Center": rng.choice(ccs, 8), "Annual_Salary": 2_000_000.0,
        "Start_Date": pd.to_datetime(["2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01",
                                      "2026-08-01", "2026-09-01", "2026-10-01", "2026-11-01"]),
        "Type": "TBH"})
    return hr, pd.concat([plan, tbh], ignore_index=True)


def check(hr, plan):
    issues = []
    existing = plan[plan.Type == "Existing"]
    m = hr.merge(existing, on="Worker_ID", how="outer", suffixes=("_HR", "_Plan"), indicator=True)

    for _, r in m[(m._merge == "left_only") & (m.Status == "Active")].iterrows():
        issues.append(["Missing new hire", r.Worker_ID, r.Cost_Center_HR, "Active in HR, missing from plan",
                       r.Annual_Salary_HR / 12, "Add worker to the plan"])
    for _, r in m[(m._merge == "both") & (m.Status == "Terminated")].iterrows():
        issues.append(["Leaver still in plan", r.Worker_ID, r.Cost_Center_Plan, f"Terminated {r.Term_Date:%Y-%m-%d}, still in plan",
                       -r.Annual_Salary_Plan / 12, "Remove or end-date in the plan"])
    both = m[(m._merge == "both") & (m.Status == "Active")]
    diff = (both.Annual_Salary_HR - both.Annual_Salary_Plan) / both.Annual_Salary_Plan
    for _, r in both[diff.abs() > SALARY_TOLERANCE].iterrows():
        issues.append(["Salary out of date", r.Worker_ID, r.Cost_Center_Plan,
                       f"Salary differs: HR {r.Annual_Salary_HR:,.0f} vs plan {r.Annual_Salary_Plan:,.0f}",
                       (r.Annual_Salary_HR - r.Annual_Salary_Plan) / 12, "Reload salary from HR"])
    for _, r in both[both.Cost_Center_HR != both.Cost_Center_Plan].iterrows():
        issues.append(["Cost center transfer", r.Worker_ID, r.Cost_Center_Plan, f"Cost center moved to {r.Cost_Center_HR}",
                       0.0, "Move worker to the new cost center"])
    tbh = plan[(plan.Type == "TBH") & (plan.Start_Date < AS_OF)]
    for _, r in tbh.iterrows():
        issues.append(["TBH start date passed", r.Worker_ID, r.Cost_Center, f"TBH start date {r.Start_Date:%Y-%m-%d} has passed",
                       -r.Annual_Salary / 12, "Confirm hire or push the start date"])
    out = pd.DataFrame(issues, columns=["Issue_Type", "Worker_ID", "Cost_Center", "Issue", "Monthly_Cost_Impact", "Action"])
    out["Monthly_Cost_Impact"] = out.Monthly_Cost_Impact.round(0)
    return out.sort_values("Monthly_Cost_Impact", key=abs, ascending=False)


def run(hr, plan):
    os.makedirs(OUT, exist_ok=True)
    issues = check(hr, plan)
    issues.to_csv(os.path.join(OUT, "workforce_issues.csv"), index=False)
    by_type = issues.groupby("Issue_Type").agg(Count=("Worker_ID", "count"), Monthly_Impact=("Monthly_Cost_Impact", "sum"))
    facts = f"As of {AS_OF:%Y-%m-%d}. Issues found: {len(issues)}. " \
            f"Net monthly cost impact: {issues.Monthly_Cost_Impact.sum():,.0f}.\n" + \
            "\n".join(f"{k}: {int(r.Count)} workers, monthly impact {r.Monthly_Impact:,.0f}"
                      for k, r in by_type.iterrows())
    text = rewrite(facts, "Write a short action note for the FP&A workforce planner.")
    if not text or not numbers_match(facts, text)[0]:
        text = facts
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("# Workforce plan check\n\n" + text + "\n")
    print(text)
    return issues


if __name__ == "__main__":
    if len(sys.argv) == 3:
        hr_df = pd.read_csv(sys.argv[1], parse_dates=["Hire_Date", "Term_Date"])
        plan_df = pd.read_csv(sys.argv[2], parse_dates=["Start_Date"])
    else:
        hr_df, plan_df = synthetic_data()
    run(hr_df, plan_df)
