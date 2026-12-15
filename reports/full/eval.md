# Evaluation report

- **profile:** `full`
- **base_model:** `Qwen/Qwen2.5-0.5B-Instruct@7ae5576`
- **adapter_run_id:** `76d7299e2d2c4e8fbaa887e4e381e22b`
- **test_examples:** `3071`
- **test_data_version:** `6f58a96334090def5713b3970d9006f1`
- **prompt_version:** `v1`

## Overall

| Metric | Base | Fine-tuned | Δ |
|---|---|---|---|
| execution_match | 40.1% | 61.8% | +21.7% |
| exact_match | 18.7% | 34.2% | +15.5% |
| executes | 81.8% | 98.0% | +16.2% |
| clean_format | 99.5% | 100.0% | +0.5% |

Paired comparison: fine-tuning **fixed 809** examples and **broke 143** (exact McNemar p = 1.9e-113).

## Execution accuracy by complexity

| Complexity | n | Base | Fine-tuned |
|---|---|---|---|
| aggregation | 731 | 28.2% | 60.5% |
| basic SQL | 1586 | 53.7% | 69.7% |
| multiple_joins | 54 | 13.0% | 37.0% |
| set operations | 22 | 13.6% | 36.4% |
| single join | 417 | 27.8% | 57.8% |
| subqueries | 144 | 25.7% | 38.2% |
| window functions | 117 | 8.5% | 22.2% |

## Metric definitions

- **execution_match**: generated SQL returns the same rows as the gold SQL (order-sensitive only when the gold query has ORDER BY). Main metric.
- **exact_match**: same SQL text after lowercasing and whitespace normalization.
- **executes**: generated SQL runs without error in SQLite.
- **clean_format**: the answer is bare SQL, no markdown or explanations (markdown is stripped before scoring, so the base model is not penalized twice).
