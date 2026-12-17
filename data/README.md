# Data card

## Source
- **Dataset:** [gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)
- **License:** Apache-2.0
- **Revision:** pinned in `params.yaml` (`data.revision`), so a new upload upstream never changes our data silently.
- **Nature:** synthetic (LLM-generated) English questions over 100 domains, each with its own schema, sample rows and gold SQL.

## Layout

| Folder | Content | Written by |
|---|---|---|
| `raw/` | Original parquet files, byte-identical to the Hub (sha256 checked on download) | `download` stage only |
| `processed/<profile>/` | Derived dataset: cleaned, filtered, sampled (`smoke` or `full`) | `prepare@<profile>` stage |

The original data is never modified. Any change produces a new derived dataset.

## Splits

| File | Source | Purpose |
|---|---|---|
| `train.jsonl` | original train split | fitting the adapter |
| `validation.jsonl` | original train split, disjoint from train | validation loss during training; choosing hyperparameters |
| `test.jsonl` | original test split | final base vs fine-tuned comparison, used only after training |

Sizes per profile are set in `params.yaml` (`null` = every usable example). Full profile:
66,870 / 1,000 / 3,071.

## What the model sees
Each example becomes a one-turn conversation built by `text2sql.core.prompt.build_messages`:
system instruction (versioned in `prompts/`) → user (schema + question) → assistant (gold SQL).

## Columns kept
| Column (ours) | From | Used for |
|---|---|---|
| `question` | `sql_prompt` | model input |
| `schema` | `CREATE` statements of `sql_context` | model input |
| `sql` | `sql` | model target |
| `data` | `INSERT`/other statements of `sql_context` | evaluation only: fills the SQLite DB the queries run against. Never shown to the model (in production nobody sends the table contents, and it would waste tokens) |
| `complexity` | `sql_complexity` | per-category evaluation report |
| `id` | `id` | traceability |

Dropped: `domain`, `sql_task_type`, the three `*_description` columns (repeated category text) and `sql_explanation` (we want SQL-only answers).

## Filters
| Rule | Applies to | Why |
|---|---|---|
| Question, schema and SQL are present | train + test | Some source rows have a `sql_context` with no `CREATE TABLE` (e.g. just a table name) |
| Gold SQL is a single `SELECT`/`WITH` | train + test | The API is read-only; don't teach the model to write `DELETE`/`UPDATE` |
| Gold SQL runs in SQLite | train + test | Many rows use MySQL/Postgres syntax; training on them teaches SQL that fails on our engine |
| Has sample rows (`data`) | test | On empty tables almost any query returns nothing, so wrong answers would score as correct |
| Gold SQL returns at least one row | test | Same reason |
| Question and SQL not in the original train split | test | A question seen in training inflates the score (contamination). Checked against the full split, so the test set does not change with `train_size` |
| No duplicate question on the same schema | train + test | Repeated examples over-weight one pattern |

Whitespace around questions and SQL is trimmed; nothing else in the text is changed.
Every row of each original split is cleaned first. The profile's sizes are then drawn with a split stratified by `complexity` (scikit-learn, seeded by `data.seed`), so train, validation and test keep the same mix of query types as the cleaned data. Rejection counts, split sizes and the complexity mix of each split are written to `data/processed/<profile>/stats.json` (`dvc metrics show`).

## Known limitations
- Synthetic data: questions are cleaner and more explicit than real user questions.
- English only. A rioplatense Spanish split is a planned future contribution (SomosNLP); the record format above is language-agnostic.
- Small tables (a handful of rows), so some wrong queries can still return the right result by chance.
