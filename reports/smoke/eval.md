# Evaluation report

- **profile:** `smoke`
- **base_model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct@2e1fd39`
- **adapter_run_id:** `b5f8830494174c728cb3f1622b5692d6`
- **test_examples:** `200`
- **test_data_version:** `47b5d64e12114bbdf497fb0e12f160cb`
- **prompt_version:** `v1`

## Overall

| Metric | Base | Fine-tuned | Δ |
|---|---|---|---|
| execution_match | 50.0% | 62.5% | +12.5% |
| exact_match | 27.0% | 31.0% | +4.0% |
| executes | 88.0% | 96.5% | +8.5% |
| clean_format | 100.0% | 100.0% | +0.0% |

Paired comparison: fine-tuning **fixed 36** examples and **broke 11** (exact McNemar p = 0.00035).

## Execution accuracy by complexity

| Complexity | n | Base | Fine-tuned |
|---|---|---|---|
| aggregation | 44 | 40.9% | 65.9% |
| basic SQL | 102 | 66.7% | 70.6% |
| multiple_joins | 5 | 20.0% | 20.0% |
| set operations | 1 | 0.0% | 100.0% |
| single join | 30 | 36.7% | 60.0% |
| subqueries | 7 | 28.6% | 57.1% |
| window functions | 11 | 0.0% | 0.0% |

## Metric definitions

- **execution_match**: generated SQL returns the same rows as the gold SQL (order-sensitive only when the gold query has ORDER BY). Main metric.
- **exact_match**: same SQL text after lowercasing and whitespace normalization.
- **executes**: generated SQL runs without error in SQLite.
- **clean_format**: the answer is bare SQL, no markdown or explanations (markdown is stripped before scoring, so the base model is not penalized twice).
