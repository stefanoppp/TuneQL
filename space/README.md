---
title: TuneQL
emoji: 🦀
colorFrom: purple
colorTo: pink
sdk: gradio
sdk_version: 6.33.1
python_version: '3.12'
app_file: app.py
pinned: false
license: apache-2.0
short_description: Text-to-SQL with a LoRA fine-tuned open-weight LLM
models:
  - {{ADAPTER_REPO}}
  - {{BASE_MODEL}}
---

# TuneQL demo

Turns a question in English into a SQLite query, using
[{{BASE_MODEL}}](https://huggingface.co/{{BASE_MODEL}}) with the LoRA adapter
[{{ADAPTER_REPO}}](https://huggingface.co/{{ADAPTER_REPO}}) (revision `{{ADAPTER_REVISION}}`).

- Paste a schema (`CREATE TABLE ...`), optional sample rows (`INSERT ... VALUES`) and a question.
- The answer passes the TuneQL guardrails: input length limits and a read-only SQL policy
  (a single `SELECT`, checked with sqlglot).
- The SQL runs on a throwaway in-memory SQLite database, so you can see whether it works.

This Space is built from the [TuneQL repository](https://github.com/stefanoppp/TuneQL) with `make space`: do not edit it here,
changes are overwritten on the next publish.

License: Apache-2.0 (base model, adapter, dataset `gretelai/synthetic_text_to_sql` and code).
