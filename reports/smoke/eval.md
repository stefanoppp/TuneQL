# Evaluation report

- **profile:** `smoke`
- **base_model:** `Qwen/Qwen2.5-0.5B-Instruct@7ae5576`
- **adapter_run_id:** `660a469e0c374e3388349763316950df`
- **test_examples:** `200`
- **test_data_version:** `47b5d64e12114bbdf497fb0e12f160cb`
- **prompt_version:** `v1`

## Overall

| Metric | Base | Fine-tuned | Δ |
|---|---|---|---|
| execution_match | 41.5% | 51.0% | +9.5% |
| exact_match | 21.0% | 26.0% | +5.0% |
| executes | 83.5% | 90.0% | +6.5% |
| clean_format | 100.0% | 100.0% | +0.0% |

Paired comparison: fine-tuning **fixed 30** examples and **broke 11** (exact McNemar p = 0.0043).

## Execution accuracy by complexity

| Complexity | n | Base | Fine-tuned |
|---|---|---|---|
| aggregation | 44 | 31.8% | 50.0% |
| basic SQL | 102 | 58.8% | 63.7% |
| multiple_joins | 5 | 0.0% | 20.0% |
| set operations | 1 | 0.0% | 100.0% |
| single join | 30 | 23.3% | 33.3% |
| subqueries | 7 | 28.6% | 42.9% |
| window functions | 11 | 0.0% | 0.0% |

## Metric definitions

- **execution_match**: generated SQL returns the same rows as the gold SQL (order-sensitive only when the gold query has ORDER BY). Main metric.
- **exact_match**: same SQL text after lowercasing and whitespace normalization.
- **executes**: generated SQL runs without error in SQLite.
- **clean_format**: the answer is bare SQL, no markdown or explanations (markdown is stripped before scoring, so the base model is not penalized twice).
