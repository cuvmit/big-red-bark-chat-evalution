# AGENTS.md

## Overview

Python evaluation toolkit for the "Big Red Bark Chat" veterinary chatbot (Cornell). Five standalone scripts in `src/` that pull data from DynamoDB and use AWS Bedrock LLMs for analysis.

## Setup

No `requirements.txt` or `pyproject.toml` exists. Install manually:

```
pip install boto3 openpyxl numpy scipy
```

AWS credentials must be available in the environment (ambient auth, `us-east-1` region). DynamoDB table: `big-red-dog-chat-prod`.

## Running Scripts

All scripts run from the **repo root** (not `src/`). They create `runs/` directories relative to CWD.

```
python src/data-set-brbc.py          # PII-redacted dataset export (supports --resume)
python src/questions_eval.py         # Topic/category summary
python src/full_eval.py              # Quality evaluation (6 dimensions)
python src/feedback_eval.py          # Feedback rating analysis
python src/replay.py                 # Controlled RAG comparison (4 phases)
```

Only `data-set-brbc.py` supports `--resume` for interrupted runs.

## Architecture Quirks

- **Map-reduce pattern**: `questions_eval.py`, `full_eval.py`, `feedback_eval.py` batch-process records then merge summaries. `full_eval.py` uses hierarchical merge (groups of 15).
- **`replay.py` caching**: Phase 1 saves `categorized_questions_cache.json` in CWD; subsequent runs skip categorization if this file exists.
- **`replay.py` model resolution**: Compares production RAG responses against same-model baselines using a date-aware model/prompt timeline.
- **Rate limiting**: `time.sleep(0.5–1s)` between API calls; `replay.py` retries failures with exponential backoff (3 passes).
- **`full_eval.py` re-merge**: `load_batch_results()` lets you re-run only the merge step from saved batch files.

## Conventions

- No tests, linter, formatter, or CI config exists.
- No `.gitignore` — avoid committing `runs/`, checkpoint files, or generated reports.
- Global-scope AWS clients; no dependency injection.
- Product was renamed "Big Red Dog" → "Big Red Bark" but the DynamoDB table still uses the old name.
