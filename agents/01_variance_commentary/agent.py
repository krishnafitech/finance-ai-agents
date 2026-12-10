"""Agent 01: budget vs actual variance commentary.

Problem: every month FP&A writes variance commentary by hand. Most of the time
goes into finding which lines are material and which cost centers drive them.

What the agent does:
  1. Load budget and actuals by account, cost center and month.
  2. Compute variance for the month and year to date.
  3. Keep only material lines (amount AND percent thresholds).
  4. For each material line, find the cost centers that explain most of it.
  5. Draft commentary. Template text by default, LLM rewrite if a key is set.
  6. Check that the LLM text uses only numbers from step 1 to 4.

Run:  python agent.py            (uses synthetic data)
      python agent.py --month 2026-06 --data my_file.csv
Input columns: Month, Account, Cost_Center, Budget, Actual
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.llm import numbers_match, rewrite  # noqa: E402

AMOUNT_THRESHOLD = 20_000
PCT_THRESHOLD = 0.05
OUT = os.path.join(os.path.dirname(__file__), "outputs")


def synthetic_data(seed=7):
    rng = np.random.default_rng(seed)
    months = pd.period_range("2026-01", "2026-06", freq="M").astype(str)
    accounts = {"Revenue": 2_400_000, "Salaries": -900_000, "Contractors": -150_000,
                "Travel": -60_000, "Software": -120_000, "Marketing": -200_000}
    ccs = ["CC100 Sales", "CC200 Engineering", "CC300 Finance", "CC400 Marketing", "CC500 Support"]
    rows = []
    for m in months:
        for acct, base in accounts.items():
            for cc in ccs:
                b = base / len(ccs) * rng.uniform(0.8, 1.2)
                a = b * rng.normal(1.0, 0.04)
                rows.append([m, acct, cc, round(b), round(a)])
    df = pd.DataFrame(rows, columns=["Month", "Account", "Cost_Center", "Budget", "Actual"]).astype({"Actual": float})
    # planted stories so the output has something real to explain
    last = months[-1]
    df.loc[(df.Month == last) & (df.Account == "Contractors") & (df.Cost_Center == "CC200 Engineering"), "Actual"] *= 3.0
    df.loc[(df.Month == last) & (df.Account == "Revenue") & (df.Cost_Center == "CC100 Sales"), "Actual"] *= 0.70
    df.loc[(df.Month == last) & (df.Account == "Travel") & (df.Cost_Center == "CC400 Marketing"), "Actual"] *= 3.0
    df["Actual"] = df["Actual"].round()
    return df


def variance_table(df, month):
    cur = df[df.Month == month].groupby("Account")[["Budget", "Actual"]].sum()
    ytd = df[df.Month <= month].groupby("Account")[["Budget", "Actual"]].sum()
    t = cur.join(ytd, rsuffix="_YTD")
    t["Var"] = t.Actual - t.Budget
    t["Var_Pct"] = t.Var / t.Budget.abs()
    t["Var_YTD"] = t.Actual_YTD - t.Budget_YTD
    # favourable when revenue is above budget or cost is below budget
    t["Direction"] = np.where(t.Var > 0, "favourable", "unfavourable")
    return t


def material(t):
    return t[(t.Var.abs() >= AMOUNT_THRESHOLD) & (t.Var_Pct.abs() >= PCT_THRESHOLD)]


def drivers(df, month, account, top=2):
    d = df[(df.Month == month) & (df.Account == account)].copy()
    d["Var"] = d.Actual - d.Budget
    total = d.Var.sum()
    d["Share"] = d.Var / total if total else 0
    # biggest contributors in the same direction as the line total
    return d.sort_values("Var", ascending=total < 0).head(top)


def fmt(x):
    return f"{x:,.0f}"


def build_facts(df, month):
    t = variance_table(df, month)
    m = material(t)
    lines = [f"Month: {month}. Thresholds: {fmt(AMOUNT_THRESHOLD)} and {PCT_THRESHOLD:.0%}."]
    for acct, r in m.iterrows():
        lines.append(f"{acct}: actual {fmt(r.Actual)} vs budget {fmt(r.Budget)}, "
                     f"variance {fmt(r.Var)} ({r.Var_Pct:.1%}), {r.Direction}. "
                     f"YTD variance {fmt(r.Var_YTD)}.")
        for _, d in drivers(df, month, acct).iterrows():
            lines.append(f"  driver {d.Cost_Center}: variance {fmt(d.Var)}, {d.Share:.0%} of the line.")
    if m.empty:
        lines.append("No line is above both thresholds.")
    return t, m, "\n".join(lines)


def template_commentary(facts):
    return "Draft commentary (template):\n\n" + facts


def run(df, month):
    os.makedirs(OUT, exist_ok=True)
    t, m, facts = build_facts(df, month)
    text = rewrite(facts, "Write short month-end variance commentary for a CFO. "
                          "One short paragraph per account. Plain English.")
    source = "template"
    if text:
        ok, unknown = numbers_match(facts, text)
        if ok:
            source = "llm (numbers checked)"
        else:
            print("LLM text used numbers not in the facts, falling back:", unknown)
            text = None
    if not text:
        text = template_commentary(facts)
    t.round(3).to_csv(os.path.join(OUT, f"variance_{month}.csv"))
    with open(os.path.join(OUT, f"commentary_{month}.md"), "w") as f:
        f.write(f"# Variance commentary {month}\n\nSource: {source}\n\n{text}\n")
    print(text)
    print(f"\nMaterial lines: {len(m)} of {len(t)}. Files in {OUT}")
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data")
    p.add_argument("--month")
    a = p.parse_args()
    data = pd.read_csv(a.data, dtype={"Month": str}) if a.data else synthetic_data()
    run(data, a.month or data.Month.max())
