---
name: readme-docs
description: Write or refresh the project README so a first-time visitor understands what TuneQL is, how the repository is organized and how to run it. Use when asked to document the repo, improve or restructure the README, add the logo or badges, or after a phase completes and the README status, commands or results are stale.
---

# README documentation

The README is the landing page of a public portfolio repository. A reader should be
able to answer three questions in under a minute, in this order:

1. **What is this?** (problem, approach, current status)
2. **How is it built?** (architecture, flow, repository layout)
3. **How do I run it?** (requirements, commands, expected outputs)

Everything else (API details, evaluation method, cloud mapping) is reference material
that comes after those three.

## Rules

- **English only**, plain and direct. Short sentences, active voice, no marketing fluff.
- **Facts come from the repo, never from memory.** Before writing, read the sources
  listed below and copy commands, ports, sizes and numbers from them.
- **No invented numbers.** Results, timings and sizes must appear in `reports/`,
  `NOTES.md`, `PLAN.md` or command output. Mark estimates as estimates.
- **No personal data** about the owner (name, email, machine paths, usernames).
  Use `<repo-url>` and `your-username` as placeholders.
- **No AI attribution** anywhere (no "generated with", no co-author lines).
- **Never touch git** (no commits). The user versions the repo.
- Keep the README and `PLAN.md` consistent: status, roadmap ticks and "pending" notes
  must match the phase table in `PLAN.md`.
- Relative links only for files in the repo; every linked path must exist.
- Mermaid for diagrams (GitHub renders it). Keep each diagram readable at a glance:
  at most ~15 nodes.

## Sources of truth

| Topic | Read |
|---|---|
| Status, roadmap | `PLAN.md` (phase table), `NOTES.md` (latest results), `CLAUDE.md` ("Current status") |
| Commands | `Makefile` (`make help` descriptions, default variables such as `PROFILE`, `API_PORT`) |
| Parameters, profiles | `params.yaml`, `data/processed/<profile>/stats.json` |
| Data pipeline | `dvc.yaml`, `data/README.md` |
| Serving stack, ports | `compose.yaml`, `docker/api.Dockerfile` |
| Environment variables | `.env.example`, `src/text2sql/config/settings.py` |
| API contract, errors | `src/text2sql/inference_pipeline/api/` (routes, schemas, errors) |
| Results | `reports/<profile>/eval.md` |
| Layout, dependency rules | `find src -name '*.py'`, `tests/test_architecture.py`, top-level files |
| Python version, deps | `.python-version`, `pyproject.toml` |

## Required structure

Keep this order. Sections may be short, but none of the first six may be missing.

1. **Header**: centered logo (`docs/assets/tuneql-logo.webp`, alt text "TuneQL",
   width ~240), one-line tagline, static badges (license, Python version, key tools).
   No CI badge until a CI workflow exists. The logo already contains the name, so the
   header uses an HTML `<h1>` only if the logo is missing.
2. **What is TuneQL**: 2–3 sentences (problem + approach), a "highlights" list
   (one line each), and a status callout matching `PLAN.md`.
3. **How it works**: the FTI split first (feature / training / inference pipeline:
   what each does, reads and writes), then the end-to-end flow as numbered steps (data → train → evaluate →
   register → serve), each naming its `make` target and where its output lands, then
   the architecture Mermaid diagram and one line per tool explaining its role.
4. **Quickstart**: requirements (with disk/VRAM numbers), then copy-pasteable blocks
   in the order a newcomer runs them: setup → test → pipeline → explore results →
   serve → stop. Each command has a short trailing comment with what it does.
5. **Repository layout**: an annotated tree covering top-level files *and* generated
   outputs (`data/`, `models/`, `reports/`, `mlruns/`), marking which folders are
   generated, which are versioned by DVC and which must never be edited by hand
   (`data/raw/`).
   Keep the "Changing the base model" section in sync with the `model` section of
   `params.yaml`.
6. **Commands**: table of `make` targets, consistent with `make help`.
7. Reference sections, as needed: profiles, configuration and secrets, API (request,
   response, guardrails, errors, design), evaluation and current results, model
   versioning, data, tooling and cloud equivalents (keep the AWS / GCP table), roadmap.
8. **License**: project license plus the licenses of the base model and dataset.

Add a short table of contents after the header when the README has more than eight
sections.

## Procedure

1. Read every source in the table above that the change touches (for a full rewrite,
   all of them).
2. Draft the README following the required structure.
3. Verify:
   - every `make` target mentioned exists in the `Makefile`;
   - every relative link and image path exists (`ls` them);
   - numbers match their source file;
   - status and roadmap match `PLAN.md`;
   - Mermaid blocks have balanced brackets and quoted labels where they contain
     special characters.
4. Run `make lint` only if code changed (docs-only changes need no lint run).
5. Report to the user: what changed, what was verified, and any fact that could not
   be confirmed from the repo.
