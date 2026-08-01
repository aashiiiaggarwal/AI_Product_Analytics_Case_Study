"""
AI Product Analytics & Experimentation Case Study
===================================================

Portfolio project demonstrating SQL analytics, Python data analysis,
product metrics thinking, and A/B testing methodology.

IMPORTANT: All interaction data used here is SYNTHETIC. It is generated
with realistic, documented correlations (e.g. category -> latency,
latency -> regeneration probability, treatment -> lower regeneration
rate) purely to give the analysis something meaningful to find. Nothing
in this script or its outputs represents real user data, a real product,
or a real measured business impact.

Pipeline:
    1. Generate synthetic interaction data (100,000 rows / 8,000 users)
    2. Save a small sample CSV (1,000 rows) for quick inspection
    3. Run SQL analysis in DuckDB (category performance + A/B test)
    4. Run a Chi-Square test of independence on experiment_group vs
       was_regenerated
    5. Produce three charts summarizing the findings
"""

import os
from datetime import datetime, timedelta

import duckdb
import matplotlib
matplotlib.use("Agg")  # non-interactive backend: we only save PNGs, never show()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
N_INTERACTIONS = 100_000
N_USERS = 8_000
SAMPLE_ROWS = 1_000
CATEGORIES = ["Coding", "Writing", "Reasoning", "Data Analysis", "Summarization"]

# Repo-relative paths so the script works regardless of the caller's cwd
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
IMAGES_DIR = os.path.join(BASE_DIR, "images")
SQL_DIR = os.path.join(BASE_DIR, "sql")


# ---------------------------------------------------------------------------
# 1. Setup
# ---------------------------------------------------------------------------
def setup_directories():
    """Create output folders if they don't already exist."""
    for directory in (DATA_DIR, OUTPUTS_DIR, IMAGES_DIR):
        os.makedirs(directory, exist_ok=True)
    print(f"Directories ready: {DATA_DIR}, {OUTPUTS_DIR}, {IMAGES_DIR}")


# ---------------------------------------------------------------------------
# 2. Synthetic data generation
# ---------------------------------------------------------------------------
def generate_interaction_data(
    n_interactions=N_INTERACTIONS, n_users=N_USERS, seed=RANDOM_SEED
):
    """
    Generate a synthetic AI-assistant interaction log.

    Design decisions (documented so the correlations are defensible in an
    interview, not just "random numbers that happen to look nice"):

    - prompt_category is drawn from a non-uniform distribution because real
      product usage is rarely evenly split across use cases.
    - input/output token counts vary by category (e.g. Summarization takes
      long input and produces short output; Writing does the opposite).
    - latency_ms is drawn from a per-category normal distribution, with
      Coding and Reasoning centered higher than the other categories to
      reflect heavier reasoning/compute per request.
    - was_regenerated is modeled as a Bernoulli draw whose probability is a
      baseline rate PLUS a penalty when latency exceeds 2500ms PLUS a
      treatment-group discount. This lets us recover all three effects
      later purely from the data, the same way we would in a real
      experiment analysis.
    """
    rng = np.random.default_rng(seed)

    interaction_id = np.arange(1, n_interactions + 1)
    user_id = rng.integers(1, n_users + 1, size=n_interactions)

    # --- Timestamps -----------------------------------------------------
    # Uniformly distributed across a realistic 30-60 day analysis window.
    # The window length itself is randomized so re-running with a
    # different seed still produces a plausible study period.
    window_days = int(rng.integers(30, 61))
    window_end = datetime(2025, 6, 1)  # fixed reference date for reproducibility
    window_start = window_end - timedelta(days=window_days)
    random_offsets_seconds = rng.uniform(0, window_days * 24 * 3600, size=n_interactions)
    timestamps = [
        window_start + timedelta(seconds=float(offset)) for offset in random_offsets_seconds
    ]

    # --- Prompt category --------------------------------------------------
    # Not a uniform split - mirrors a product where coding/reasoning tasks
    # are the most common use cases.
    category_probs = [0.28, 0.22, 0.20, 0.18, 0.12]
    prompt_category = rng.choice(CATEGORIES, size=n_interactions, p=category_probs)

    # --- Token consumption by category ------------------------------------
    token_profile = {
        "Coding":         {"in_mean": 380, "in_sd": 120, "out_mean": 520, "out_sd": 180},
        "Writing":        {"in_mean": 260, "in_sd": 90,  "out_mean": 640, "out_sd": 220},
        "Reasoning":      {"in_mean": 300, "in_sd": 100, "out_mean": 480, "out_sd": 160},
        "Data Analysis":  {"in_mean": 340, "in_sd": 110, "out_mean": 410, "out_sd": 150},
        "Summarization":  {"in_mean": 550, "in_sd": 180, "out_mean": 180, "out_sd": 70},
    }
    input_tokens = np.zeros(n_interactions, dtype=int)
    output_tokens = np.zeros(n_interactions, dtype=int)
    for category, profile in token_profile.items():
        mask = prompt_category == category
        n = int(mask.sum())
        input_tokens[mask] = np.clip(
            rng.normal(profile["in_mean"], profile["in_sd"], n), 20, None
        ).astype(int)
        output_tokens[mask] = np.clip(
            rng.normal(profile["out_mean"], profile["out_sd"], n), 10, None
        ).astype(int)

    # --- Latency by category ----------------------------------------------
    # Coding and Reasoning are the heaviest / highest-latency categories.
    latency_profile = {
        "Coding":         {"mean": 2600, "sd": 700},
        "Reasoning":      {"mean": 2800, "sd": 750},
        "Data Analysis":  {"mean": 2100, "sd": 600},
        "Writing":        {"mean": 1600, "sd": 500},
        "Summarization":  {"mean": 1300, "sd": 400},
    }
    latency_ms = np.zeros(n_interactions, dtype=float)
    for category, profile in latency_profile.items():
        mask = prompt_category == category
        n = int(mask.sum())
        latency_ms[mask] = np.clip(rng.normal(profile["mean"], profile["sd"], n), 200, None)
    latency_ms = latency_ms.astype(int)

    # --- Experiment assignment ---------------------------------------------
    # Simple 50/50 randomization, as in a standard A/B test.
    experiment_group = rng.choice(["control", "treatment"], size=n_interactions, p=[0.5, 0.5])

    # --- Regeneration outcome ------------------------------------------------
    # baseline rate + latency penalty (latency > 2500ms) + treatment discount
    base_prob = 0.10
    latency_penalty = np.where(latency_ms > 2500, 0.12, 0.0)
    treatment_discount = np.where(experiment_group == "treatment", -0.04, 0.0)
    regen_prob = np.clip(base_prob + latency_penalty + treatment_discount, 0.01, 0.95)
    was_regenerated = rng.binomial(1, regen_prob).astype(bool)

    df = pd.DataFrame(
        {
            "interaction_id": interaction_id,
            "user_id": user_id,
            "timestamp": timestamps,
            "prompt_category": prompt_category,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": latency_ms,
            "was_regenerated": was_regenerated,
            "experiment_group": experiment_group,
        }
    )

    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"Generated {len(df):,} synthetic interactions for {n_users:,} users "
          f"over a {window_days}-day window.")
    return df


def save_sample_csv(df, n_rows=SAMPLE_ROWS):
    """Save a small, human-inspectable sample of the full dataset."""
    sample_path = os.path.join(DATA_DIR, "sample_interactions.csv")
    df.sample(n=n_rows, random_state=RANDOM_SEED).sort_values("timestamp").to_csv(
        sample_path, index=False
    )
    print(f"Saved {n_rows:,}-row sample to {sample_path}")


# ---------------------------------------------------------------------------
# 3. SQL analysis (DuckDB)
# ---------------------------------------------------------------------------
def _read_sql_file(filename):
    path = os.path.join(SQL_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Expected SQL file not found: {path}\n"
            "SQL files are added in a later step of this project - "
            "see README for the build order."
        )
    with open(path, "r") as f:
        return f.read()


def run_sql_analysis(df):
    """
    Register the full DataFrame as a DuckDB view and run the two analysis
    queries stored in sql/. Keeping the SQL in standalone .sql files (rather
    than inline strings) keeps the SQL portable and independently reviewable.
    """
    con = duckdb.connect(database=":memory:")
    con.register("interactions", df)

    category_summary = con.execute(_read_sql_file("01_category_performance.sql")).df()
    category_summary_path = os.path.join(OUTPUTS_DIR, "category_summary.csv")
    category_summary.to_csv(category_summary_path, index=False)
    print(f"Saved category performance summary to {category_summary_path}")

    ab_test_summary = con.execute(_read_sql_file("02_ab_test_experiment.sql")).df()
    ab_test_summary_path = os.path.join(OUTPUTS_DIR, "ab_test_summary.csv")
    ab_test_summary.to_csv(ab_test_summary_path, index=False)
    print(f"Saved A/B test summary to {ab_test_summary_path}")

    con.close()
    return category_summary, ab_test_summary


# ---------------------------------------------------------------------------
# 4. Statistical test
# ---------------------------------------------------------------------------
def run_chi_square_test(df):
    """
    Chi-Square test of independence: is regeneration rate associated with
    experiment group? This is the standard test for two categorical
    variables and is the right tool here (both experiment_group and
    was_regenerated are categorical/binary, not continuous).
    """
    contingency_table = pd.crosstab(df["experiment_group"], df["was_regenerated"])
    chi2_stat, p_value, dof, expected = stats.chi2_contingency(contingency_table)

    print("\nChi-Square Test of Independence: experiment_group vs was_regenerated")
    print(contingency_table)
    print(f"  Chi-square statistic : {chi2_stat:.4f}")
    print(f"  Degrees of freedom   : {dof}")
    print(f"  P-value              : {p_value:.6f}")

    alpha = 0.05
    if p_value < alpha:
        print(f"  Result: statistically significant at alpha={alpha} "
              "- regeneration rate differs by experiment group.")
    else:
        print(f"  Result: not statistically significant at alpha={alpha}.")

    return chi2_stat, dof, p_value


# ---------------------------------------------------------------------------
# 5. Visualizations
# ---------------------------------------------------------------------------
def plot_latency_distribution(df):
    """Histogram of latency, split by category, to show the latency gap
    between compute-heavy categories (Coding/Reasoning) and lighter ones."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for category in CATEGORIES:
        subset = df.loc[df["prompt_category"] == category, "latency_ms"]
        ax.hist(subset, bins=40, alpha=0.5, label=category)
    ax.axvline(2500, color="black", linestyle="--", linewidth=1, label="2500ms threshold")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Number of interactions")
    ax.set_title("Latency Distribution by Prompt Category (Synthetic Data)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path = os.path.join(IMAGES_DIR, "latency_distribution.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


def plot_category_failure_rate(category_summary):
    """Bar chart of regeneration rate by category, sourced from the SQL
    category_summary output so the chart matches the exported CSV."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ordered = category_summary.sort_values("regeneration_rate", ascending=False)
    ax.bar(ordered["prompt_category"], ordered["regeneration_rate"], color="#4C72B0")
    ax.set_xlabel("Prompt Category")
    ax.set_ylabel("Regeneration Rate")
    ax.set_title("Regeneration ('Failure') Rate by Category (Synthetic Data)")
    ax.set_ylim(0, max(ordered["regeneration_rate"]) * 1.3)
    for i, value in enumerate(ordered["regeneration_rate"]):
        ax.text(i, value, f"{value:.1%}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    out_path = os.path.join(IMAGES_DIR, "category_failure_rate.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


def plot_ab_test_comparison(ab_test_summary):
    """Bar chart comparing control vs treatment regeneration rate, sourced
    from the SQL ab_test_summary output."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(
        ab_test_summary["experiment_group"],
        ab_test_summary["regeneration_rate"],
        color=["#C44E52", "#55A868"],
    )
    ax.set_xlabel("Experiment Group")
    ax.set_ylabel("Regeneration Rate")
    ax.set_title("A/B Test: Regeneration Rate, Control vs Treatment (Synthetic Data)")
    for i, value in enumerate(ab_test_summary["regeneration_rate"]):
        ax.text(i, value, f"{value:.1%}", ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    out_path = os.path.join(IMAGES_DIR, "ab_test_comparison.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("AI Product Analytics & Experimentation Case Study")
    print("NOTE: all data below is SYNTHETIC, generated for portfolio purposes.")
    print("=" * 70)

    setup_directories()

    df = generate_interaction_data()
    save_sample_csv(df)

    category_summary, ab_test_summary = run_sql_analysis(df)
    print("\nCategory performance summary:")
    print(category_summary)
    print("\nA/B test summary:")
    print(ab_test_summary)

    run_chi_square_test(df)

    plot_latency_distribution(df)
    plot_category_failure_rate(category_summary)
    plot_ab_test_comparison(ab_test_summary)

    print("\nPipeline complete. See outputs/ for CSVs and images/ for charts.")


if __name__ == "__main__":
    main()
