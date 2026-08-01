SELECT 
    prompt_category,
    COUNT(*) AS total_prompts,
    ROUND(AVG(latency_ms), 0) AS avg_latency_ms,
    AVG(CASE WHEN was_regenerated THEN 1.0 ELSE 0.0 END) AS regeneration_rate,
    ROUND(SUM(input_tokens + output_tokens) / 1000000.0, 2) AS total_tokens_millions
FROM interactions
GROUP BY prompt_category
ORDER BY regeneration_rate DESC;
