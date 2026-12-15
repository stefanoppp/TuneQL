# Evaluation report

- **profile:** `full`
- **base_model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct@2e1fd39`
- **adapter_run_id:** `98279f2ab1154ed8897e09a7bc65b424`
- **test_examples:** `3071`
- **test_data_version:** `6f58a96334090def5713b3970d9006f1`
- **prompt_version:** `v1`

## Overall

| Metric | Base | Fine-tuned | Δ |
|---|---|---|---|
| execution_match | 49.4% | 65.8% | +16.4% |
| exact_match | 26.0% | 36.3% | +10.3% |
| executes | 89.5% | 99.0% | +9.5% |
| clean_format | 100.0% | 100.0% | +0.0% |

Paired comparison: fine-tuning **fixed 646** examples and **broke 142** (exact McNemar p = 1.6e-77).

## Execution accuracy by complexity

| Complexity | n | Base | Fine-tuned |
|---|---|---|---|
| aggregation | 731 | 39.4% | 64.8% |
| basic SQL | 1586 | 60.7% | 71.9% |
| multiple_joins | 54 | 33.3% | 57.4% |
| set operations | 22 | 18.2% | 40.9% |
| single join | 417 | 42.4% | 65.7% |
| subqueries | 144 | 35.4% | 44.4% |
| window functions | 117 | 14.5% | 24.8% |

## Metric definitions

- **execution_match**: generated SQL returns the same rows as the gold SQL (order-sensitive only when the gold query has ORDER BY). Main metric.
- **exact_match**: same SQL text after lowercasing and whitespace normalization.
- **executes**: generated SQL runs without error in SQLite.
- **clean_format**: the answer is bare SQL, no markdown or explanations (markdown is stripped before scoring, so the base model is not penalized twice).
