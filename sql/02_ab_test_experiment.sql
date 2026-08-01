-- ============================================================================
-- 02_ab_test_experiment.sql
--
-- Purpose: Compare control vs treatment experiment groups on the two
-- headline metrics that matter for this experiment - regeneration rate
-- (reliability/satisfaction proxy) and latency (speed). This is the
-- descriptive companion to the Chi-Square significance test run in
-- src/main.py; this query answers "what is the effect size and direction?"
-- while the Chi-Square test answers "is it statistically significant?"
--
-- Run against the DuckDB view "interactions" (registered from the pandas
-- DataFrame in src/main.py). Data is synthetic - see README.
-- ============================================================================

SELECT
    experiment_group,

    -- Sample size per arm - always report this alongside rates so the
    -- reader can judge how much data backs each estimate
    COUNT(*) AS interaction_count,

    -- Primary experiment metric: regeneration rate
    ROUND(AVG(CASE WHEN was_regenerated THEN 1.0 ELSE 0.0 END), 4) AS regeneration_rate,

    -- Secondary metric: average latency, to check the groups are otherwise
    -- comparable (randomization check) and to see if latency itself moved
    ROUND(AVG(latency_ms), 1) AS avg_latency_ms,

    -- Raw regeneration count, useful for reconstructing a contingency table
    -- outside of Python if needed (e.g. for a quick manual Chi-Square check)
    SUM(CASE WHEN was_regenerated THEN 1 ELSE 0 END) AS regenerated_count

FROM interactions
GROUP BY experiment_group
ORDER BY experiment_group;
