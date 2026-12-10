"""Agent 02: journal entry review queue.

Problem: controllers cannot review every manual journal before close. Sampling
misses the risky ones, and pure ML scores are hard to explain to auditors.

What the agent does:
  1. Load journal lines (Workday Financials style export).
  2. Run clear, explainable rules (weekend posting, round amounts, period-end
     manual entries to revenue, same user creating and approving, duplicates).
  3. Add an Isolation Forest score for lines that look unusual overall.
  4. Rank lines by risk and give every flag a plain reason.
  5. Write a review queue CSV and a short summary (LLM rewrite optional).

Run:  python agent.py
Input columns: Journal_ID, Line, Posted_Date, Ledger_Account, Amount,
               Source, Created_By, Approved_By, Memo
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.llm import numbers_match, rewrite  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "outputs")
RULE_WEIGHTS = {"weekend_posting": 2, "round_amount": 1, "period_end_manual_revenue": 3,
                "self_approved": 3, "possible_duplicate": 2, "large_manual": 2}


def synthetic_data(seed=3, n=1500):
    rng = np.random.default_rng(seed)
    accounts = ["4000 Revenue", "5000 Cost of Sales", "6100 Salaries", "6200 Travel",
                "6300 Software", "1200 Accounts Receivable", "2100 Accrued Liabilities"]
    users = ["user_a", "user_b", "user_c", "user_d", "integration"]
    dates = pd.bdate_range("2026-06-01", "2026-06-30")
    df = pd.DataFrame({
        "Journal_ID": [f"JE-{10000 + i // 2}" for i in range(n)],
        "Line": [i % 2 + 1 for i in range(n)],
        "Posted_Date": rng.choice(dates, n),
        "Ledger_Account": rng.choice(accounts, n, p=[.12, .12, .2, .14, .14, .14, .14]),
        "Amount": np.round(rng.lognormal(8, 1.1, n), 2),
        "Source": rng.choice(["Integration", "Manual"], n, p=[.75, .25]),
        "Created_By": rng.choice(users, n),
        "Memo": rng.choice(["accrual", "reclass", "monthly charge", "true-up", "allocation"], n),
    })
    df["Approved_By"] = [rng.choice([u for u in users if u != c]) for c in df.Created_By]
    # planted risks
    idx = rng.choice(n, 12, replace=False)
    df.loc[idx[:3], "Posted_Date"] = pd.Timestamp("2026-06-27")  # Saturday
    df.loc[idx[3:6], ["Ledger_Account", "Source", "Posted_Date"]] = ["4000 Revenue", "Manual", pd.Timestamp("2026-06-30")]
    df.loc[idx[3:6], "Amount"] = 250000.0
    df.loc[idx[6:8], "Approved_By"] = df.loc[idx[6:8], "Created_By"]
    df.loc[idx[6:8], "Source"] = "Manual"
    dup = df.loc[idx[8]].copy(); dup["Journal_ID"] = "JE-99999"
    df = pd.concat([df, dup.to_frame().T], ignore_index=True)
    df["Posted_Date"] = pd.to_datetime(df.Posted_Date)
    df["Amount"] = df.Amount.astype(float)
    return df


def apply_rules(df):
    f = pd.DataFrame(index=df.index)
    manual = df.Source.eq("Manual")
    f["weekend_posting"] = df.Posted_Date.dt.dayofweek >= 5
    f["round_amount"] = manual & (df.Amount >= 10_000) & (df.Amount % 1000 == 0)
    last3 = df.Posted_Date >= df.Posted_Date.max() - pd.Timedelta(days=2)
    f["period_end_manual_revenue"] = manual & last3 & df.Ledger_Account.str.startswith("4")
    f["self_approved"] = df.Created_By.eq(df.Approved_By) & df.Created_By.ne("integration")
    key = ["Ledger_Account", "Amount", "Posted_Date", "Memo"]
    f["possible_duplicate"] = df.duplicated(key, keep=False) & df.Journal_ID.ne(df.Journal_ID.shift())
    f["large_manual"] = manual & (df.Amount > df.Amount.quantile(0.99))
    return f


def ml_score(df):
    X = pd.DataFrame({
        "log_amount": np.log1p(df.Amount),
        "dow": df.Posted_Date.dt.dayofweek,
        "day": df.Posted_Date.dt.day,
        "manual": df.Source.eq("Manual").astype(int),
        "acct": df.Ledger_Account.astype("category").cat.codes,
    })
    model = IsolationForest(n_estimators=200, contamination=0.02, random_state=0).fit(X)
    return -model.score_samples(X)  # higher = more unusual


def run(df):
    os.makedirs(OUT, exist_ok=True)
    flags = apply_rules(df)
    df = df.copy()
    df["ML_Score"] = ml_score(df).round(3)
    df["ML_Flag"] = df.ML_Score >= np.quantile(df.ML_Score, 0.98)
    df["Rule_Score"] = sum(flags[c] * w for c, w in RULE_WEIGHTS.items())
    df["Risk_Score"] = df.Rule_Score + df.ML_Flag.astype(int)
    df["Reasons"] = flags.apply(lambda r: ", ".join(c.replace("_", " ") for c in flags.columns if r[c]), axis=1)
    df.loc[df.ML_Flag & df.Reasons.eq(""), "Reasons"] = "unusual pattern (model)"
    queue = df[df.Risk_Score > 0].sort_values(["Risk_Score", "ML_Score"], ascending=False)
    queue.to_csv(os.path.join(OUT, "review_queue.csv"), index=False)

    counts = {c: int(flags[c].sum()) for c in flags.columns}
    facts = (f"Lines reviewed: {len(df)}. Lines in queue: {len(queue)} "
             f"({len(queue) / len(df):.1%} of all lines).\n"
             + "\n".join(f"{k.replace('_', ' ')}: {v}" for k, v in counts.items())
             + f"\nunusual pattern (model): {int(df.ML_Flag.sum())}")
    text = rewrite(facts, "Summarise this journal review for a controller in 4 short lines.")
    if not text or not numbers_match(facts, text)[0]:
        text = facts
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("# Journal review summary\n\n" + text + "\n")
    print(text)
    print("\nTop 5 lines to review:")
    print(queue[["Journal_ID", "Ledger_Account", "Amount", "Risk_Score", "Reasons"]].head().to_string(index=False))
    return queue


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1], parse_dates=["Posted_Date"]) if len(sys.argv) > 1 else synthetic_data()
    run(data)
