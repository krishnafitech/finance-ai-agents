# Finance AI Agents for ERP, EPM and FP&A

Small, readable AI agents for finance work in Workday Financials, Workday Adaptive Planning and similar ERP and EPM systems. Each agent solves one month-end or planning problem and runs on synthetic data, so you can try it in a minute.

## The design rule

Finance numbers must be right. So every agent here follows one rule:

- Python computes every number: variances, flags, costs, rankings.
- The LLM only rewrites facts that are already computed into readable text.
- A guardrail checks that every number in the LLM text exists in the computed facts. If not, the agent falls back to template text.

The LLM step is optional. With no API key, every agent runs fully offline.

## Agents

| # | Agent | Problem it solves | Systems |
|---|---|---|---|
| 01 | [Variance commentary](agents/01_variance_commentary/agent.py) | Finds material budget vs actual lines, the cost centers that drive them, and drafts month-end commentary | Adaptive Planning, any EPM |
| 02 | [Journal review queue](agents/02_journal_review/agent.py) | Ranks journal lines for review with plain reasons: weekend posting, period-end manual revenue, self-approval, duplicates, plus an Isolation Forest score | Workday Financials, any ERP |
| 03 | [Workforce plan check](agents/03_workforce_plan_check/agent.py) | Compares the HR worker list with the planning personnel sheet: missing hires, leavers still in plan, old salaries, transfers, TBH dates that passed | Workday HCM to Adaptive workforce |

More agents are coming. The plan is 30 agents across Workday Financials, Workday HCM and Adaptive Planning.

## Run

```
pip install -r requirements.txt
python agents/01_variance_commentary/agent.py
python agents/02_journal_review/agent.py
python agents/03_workforce_plan_check/agent.py
```

Each agent writes a CSV and a markdown summary to its own `outputs/` folder.

To use your own data, pass a CSV. The expected columns are listed at the top of each `agent.py`.

To turn on the LLM writing step:

```
pip install anthropic
export ANTHROPIC_API_KEY=your_key
```

Optional: set `FINANCE_AGENT_MODEL` to choose the model.

## Structure

```
common/llm.py              optional LLM step and the number guardrail
agents/<nn>_<name>/agent.py one agent per folder
```

## Notes

- All data is synthetic. No client data is used.
- Thresholds such as materiality and salary tolerance sit at the top of each file. Change them to match your policy.
- These are reference implementations for learning and design discussions, not production controls.
- Workday and Adaptive Planning are trademarks of Workday, Inc. This repo is not affiliated with Workday.

## Related

- [financeaidata](https://github.com/krishnafitech/financeaidata): 40 Python ML labs for ERP, EPM and FP&A
- [adaptive-planning-toolkit](https://github.com/krishnafitech/adaptive-planning-toolkit)
- [workday-integration-patterns](https://github.com/krishnafitech/workday-integration-patterns)
- [finance-data-architecture](https://github.com/krishnafitech/finance-data-architecture)

## License

MIT. Copyright (c) 2026 Krishna Singh. You may use, change and share this code if you keep the copyright notice. See [LICENSE](LICENSE).
