# AI Product Analytics & A/B Testing Case Study

A portfolio project built for the Google Data Analytics Apprenticeship application, using SQL, Python, and A/B testing to analyze usage data from a simulated AI assistant product.

**Note on the data:** everything in this repository is synthetic. I generated it in `src/main.py` using `numpy` and `pandas`, and deliberately built in realistic patterns (certain prompt categories run slower, high latency increases the chance of a regenerated response, the treatment group performs better than control) so the analysis would have something meaningful to uncover. The findings below are real outputs of the analysis, but they describe a simulated product, not an actual one — no business impact here is a claim about the real world.

## The premise

Picture using an AI chat assistant. Sometimes a response takes a while to come back. Sometimes the response isn't good enough, so you hit "Regenerate" and try again. That regenerate click is a useful signal — it's a rough proxy for "the first answer didn't satisfy the user."

This project simulates 100,000 interactions across 8,000 users and asks three questions of that data:
1. Which types of prompts have the highest regeneration ("failure") rate?
2. Is there a relationship between latency and regeneration?
3. If we tested an improvement (a treatment group vs. control), did it actually help — and can we prove that statistically, rather than just eyeballing a chart?

## What this project demonstrates

- Writing and running SQL queries against a DuckDB database (no server setup — it runs against local files)
- Data generation and wrangling in pandas/numpy
- Framing and running an A/B test analysis, including a Chi-Square significance test
- Turning statistical output into a plain-language, defensible recommendation
- Being explicit about the difference between "statistically significant" and "proven" — a distinction that matters more than it might seem

## Repo structure

```
ai-product-analytics-case-study/
├── src/
│   └── main.py                     # generates the data, runs the SQL, runs the stats, builds the charts
├── sql/
│   ├── 01_category_performance.sql
│   └── 02_ab_test_experiment.sql
├── data/
│   └── sample_interactions.csv     # 1,000-row sample, for inspecting the raw data
├── outputs/
│   ├── category_summary.csv
│   └── ab_test_summary.csv
├── images/
│   ├── latency_distribution.png
│   ├── category_failure_rate.png
│   └── ab_test_comparison.png
└── README.md
```

`data/`, `outputs/`, and `images/` are created automatically the first time you run the script — no manual setup needed.

## The dataset

| Column | Description |
|---|---|
| `interaction_id` | row identifier |
| `user_id` | 1–8,000 |
| `timestamp` | when the interaction occurred (spread across a random 30–60 day window) |
| `prompt_category` | Coding, Writing, Reasoning, Data Analysis, or Summarization |
| `input_tokens` | length of the prompt |
| `output_tokens` | length of the response |
| `latency_ms` | response time in milliseconds |
| `was_regenerated` | whether the user clicked regenerate — the dissatisfaction proxy |
| `experiment_group` | control or treatment, split roughly 50/50 |

Patterns built into the generator (parameters are documented in `main.py`):
- Coding and Reasoning have higher average latency than the other three categories
- once latency crosses 2,500ms, the probability of a regeneration increases
- the treatment group has a lower regeneration rate than control, by design
- token consumption varies by category — Summarization has long inputs and short outputs, Writing is the reverse

## Running it

```bash
pip install pandas numpy duckdb scipy matplotlib
python src/main.py
```

Everything runs locally — no API keys, accounts, or external services required. The script prints its progress, then leaves the CSVs in `outputs/` and the charts in `images/`.

## Findings

### 1. Slower categories fail more often

From [`sql/01_category_performance.sql`](sql/01_category_performance.sql) → [`outputs/category_summary.csv`](outputs/category_summary.csv)
(`prompt_category`, `total_prompts`, `avg_latency_ms`, `regeneration_rate`, `total_tokens_millions`)

Reasoning and Coding are the two slowest categories (2.8s and 2.6s average latency), and they also have the two highest regeneration rates:

- **Reasoning:** 15.7% regeneration rate
- **Coding:** 14.4% regeneration rate
- **Summarization:** 8.0% regeneration rate (lowest)

![Category failure rate](images/category_failure_rate.png)

![Latency distribution by category](images/latency_distribution.png)

**Read as a product insight:** if this were a real product, Reasoning and Coding would be the first place to look for latency improvements — they combine high usage volume with the highest failure rate, which is where an engineering investment would pay off most.

### 2. A/B test: does the treatment reduce regenerations?

From [`sql/02_ab_test_experiment.sql`](sql/02_ab_test_experiment.sql) → [`outputs/ab_test_summary.csv`](outputs/ab_test_summary.csv)
(`experiment_group`, `interaction_count`, `regeneration_rate`, `avg_latency_ms`, `regenerated_count`)

| Group | Interactions | Regeneration Rate | Avg Latency |
|---|---|---|---|
| Control | 49,950 | 14.05% | 2,171.6ms |
| Treatment | 50,050 | 9.94% | 2,175.7ms |

The treatment group's regeneration rate is about 4.1 percentage points lower than control, while average latency between the two groups is essentially identical — so the improvement isn't just a side effect of one group happening to run faster.

![A/B test comparison](images/ab_test_comparison.png)

### 3. Is that difference statistically significant?

A gap like that could plausibly be noise, so I ran a Chi-Square test of independence on `experiment_group` vs. `was_regenerated` — the right test here since both variables are categorical, not continuous.

```
χ² = 400.19
degrees of freedom = 1
p-value < 0.000001
```

That's well below the standard 0.05 threshold: at this sample size, a gap this large is very unlikely to have occurred by chance.

**Worth being precise about:** statistical significance tells us the difference is unlikely to be random noise — it does not, by itself, tell us the effect is large enough to matter practically, that it will hold up outside this dataset, or that the treatment caused it for the reason we assume. In a synthetic dataset like this one, I built the effect in deliberately, so of course it's significant. In a real experiment, significance would be the start of the conversation, not the end of it — see the next section.

**If this were a real product decision**, the next steps would be to check the effect size against a minimum meaningful threshold, confirm no guardrail metrics regressed, and check the effect holds across segments — not just ship based on a single significant p-value.

## If I were doing this with real data

Things I'd add that don't make sense for a synthetic demo but would matter with production data:

- **Effect size alongside p-value.** A confidence interval on the actual difference, and a translation into a business-relevant unit (e.g. estimated compute or support-cost impact).
- **Guardrail metrics.** Confirming the treatment didn't quietly regress something else (latency, output length, retention) while improving the headline metric.
- **Segmentation.** Checking whether the effect holds evenly across categories and user types, rather than being driven entirely by one segment.
- **Sample ratio mismatch (SRM) check.** Verifying the 50/50 split actually held in practice — a skewed split can bias results in ways that are easy to miss.
- **Peeking risk.** This analysis treats the dataset as a single final snapshot. Real experiments are usually monitored while running, which requires its own statistical handling to avoid false positives from early stopping.
- **A real data source.** Swapping the synthetic generator for an actual ingestion step (warehouse query, event stream, etc.) feeding into the same SQL and statistical logic, which was written to not depend on where the data comes from.

## Stack

Python, pandas, NumPy, DuckDB, SciPy, Matplotlib, SQL. No Docker, APIs, cloud services, or frontend — kept intentionally minimal so the focus stays on the analysis itself.
