# Big Red Bark Chatbot Evaluation

This project evaluates the Big Red Bark veterinary chatbot by analyzing its interactions with users. Four separate analyses examine different aspects of chatbot performance, each producing a detailed markdown report.

- [HuggingFace Dataset](https://huggingface.co/datasets/Sr523/big-red-bark-chat-evaluation)
- [BigRedBarkChat](https://bigredbarkchat.vet.cornell.edu)

## Analyses

### 1. Question Topic Analysis (`questions_eval.py`)

Categorizes the thousands of user questions submitted to the chatbot into topics and themes. The output reveals what users are asking about most — from breed-specific health concerns to nutrition, behavior, and emergency care — helping inform content priorities and identify gaps in coverage.

### 2. Response Quality Evaluation (`full_eval.py`)

Evaluates the quality of the chatbot's answers across six dimensions:

| Dimension | Question |
|-----------|----------|
| Readability | Is the response understandable at a 10th-grade reading level? |
| Usefulness | Does the response actually help the user? |
| Accuracy | Is the information factually correct? |
| Completeness | Does the response fully address the question? |
| Tone & Professionalism | Is the language appropriate and empathetic? |
| Conciseness | Is the response focused without unnecessary filler? |

Each dimension is scored 1–5 and the final report highlights systemic strengths, weaknesses, and specific problematic responses (e.g., factual errors or potentially harmful recommendations).

### 3. Feedback Analysis (`feedback_eval.py`)

Analyzes the subset of interactions where users left a star rating (1–5). The report covers rating distributions, trends over time, common themes in highly-rated vs. poorly-rated interactions, and actionable recommendations for improvement.

### 4. RAG Replay Evaluation (`replay.py`)

A controlled experiment measuring the value-add of RAG (Retrieval-Augmented Generation) by replaying historical questions under three conditions:

| Condition | Description |
|-----------|-------------|
| **A** | Production response (RAG + safety-constrained prompt) — already stored in DynamoDB |
| **B** | Same model + same safety prompt, but with NO RAG context (isolates RAG's contribution) |
| **C** | Same model + generic veterinary prompt, no RAG, no safety constraints (unconstrained baseline) |

Each question is date-resolved: the script determines which base model and which prompt version was active in production when the original response was generated, then uses that same model to produce the B and C responses. This ensures a fair apples-to-apples comparison.

#### Four-phase pipeline

1. **Fetch & Categorize** — Scans DynamoDB for Q&A pairs from the last 6 months, categorizes them into 10 veterinary topic buckets using an LLM, and samples up to 50 per bucket (500 total). Results are cached to `categorized_questions_cache.json` so subsequent runs skip this phase.

2. **Generate Comparison Responses** — For each sampled question, calls the date-resolved model to produce Condition B and C responses. Failed API calls are automatically retried up to 3 times with exponential backoff to maximize effective sample size.

3. **Judge Scoring** — Claude 4.7 Opus scores all three conditions on 6 dimensions (accuracy, usefulness, readability, completeness, safety, tone) on a 1–10 scale using constraint-aware judging that does not penalize policy-compliant behavior. Entries with failed model responses are excluded from scoring to avoid corrupting aggregate statistics. The judge also provides qualitative assessments: RAG value-add level (significant/moderate/minimal/none/negative), safety constraint cost level, and whether the question involves drug dosages.

4. **Final Report** — Produces a stakeholder-ready markdown report with RAG value-add analysis, safety constraint cost analysis, drug dosage handling analysis, temporal trends by model era, and actionable recommendations. Also produces a statistical validation appendix (paired t-tests, Wilcoxon signed-rank tests, Cohen's d effect sizes, 95% confidence intervals, normality tests) and exports raw scores to an Excel workbook with per-query detail and summary statistics sheets.

#### Key comparisons

| Comparison | What It Isolates |
|------------|-----------------|
| A vs B | Pure RAG retrieval value (same constraints, only RAG differs) |
| B vs C | Cost of safety constraints (same model, only prompt differs) |
| A vs C | Full system delta (RAG + constraints vs unconstrained) |

#### Model & prompt timelines

The script tracks the full history of model changes (Claude 3.5 Sonnet v1 through Claude 4.6 Sonnet) and prompt versions (v1 → v2 → v3, with v3 adding the drug dosage prohibition). Each question is resolved to the exact model and prompt that was active in production at the time it was originally answered.

#### Error handling & resilience

- Failed model API calls are marked with an `[ERROR:` prefix and retried in a separate pass (up to 3 passes with exponential backoff starting at 30s).
- Error responses are excluded from judge scoring and aggregate statistics, with excluded counts reported throughout.
- All intermediate results (per-category model responses, per-batch scores, retry-pass snapshots) are saved incrementally so runs can be inspected or resumed.

#### Output files per run

| File | Contents |
|------|----------|
| `categorized_questions.json` | All sampled questions by category |
| `model_responses/cat_*.json` | Per-category model responses (A, B, C) |
| `scores/scores_batch_*.json` | Per-batch judge scores |
| `all_model_responses.json` | Full results across all categories |
| `all_scores.json` | Complete score data with exclusion markers |
| `raw_scores_by_condition.xlsx` | Excel workbook with per-query scores and summary stats |
| `rag_delta_by_era.json` | RAG advantage (A−B) broken down by model era |
| `safety_constraint_delta.json` | Safety constraint cost (B−C) broken down by era |
| `dosage_analysis.json` | Scores specific to drug dosage questions |
| `temporal_analysis.json` | Monthly score trends and win rates |
| `final_comparison_report.md` | Full stakeholder-ready report with statistical validation |

#### Additional dependencies (beyond `boto3`)

- `numpy` — aggregate score computation
- `scipy` — paired t-tests, Wilcoxon tests, Shapiro-Wilk normality tests, skewness/kurtosis
- `openpyxl` — Excel export with styled headers and conditional formatting

## The `runs/` Directory

Each time an analysis is run, results are saved to a timestamped folder inside `runs/`. A run folder contains:

- **Batch files** (`batch_001.md`, `batch_002.md`, ...) — intermediate results from processing data in chunks
- **Intermediate merge files** (for large analyses) — partial rollups before the final summary
- **Final report** — the polished output (`brbc_topic_summary.md`, `brbc_response_evaluation.md`, `brbc_feedback_analysis.md`, or `final_comparison_report.md`)
- **Supporting data** (where applicable) — e.g., `feedback_data.csv` with raw feedback records, scored JSON files, temporal/delta analysis JSONs, raw scores Excel workbooks, model response caches

Folder names encode the model used and the timestamp, for example:

```
claude-opus-4.7-full_eval_20260521_101743/
```

This structure makes runs reproducible and comparable — the same analysis can be re-run with a different AI model and the results compared side by side.

## Output

The final deliverable of each run is a markdown report summarizing findings. These reports are intended for stakeholders evaluating chatbot performance and planning improvements.

| Analysis | Final Report | What It Answers |
|----------|-------------|-----------------|
| Question Topics | `brbc_topic_summary.md` | What are users asking about? |
| Response Quality | `brbc_response_evaluation.md` | How good are the chatbot's answers? |
| Feedback | `brbc_feedback_analysis.md` | How do users rate their experience and why? |
| RAG Replay | `final_comparison_report.md` + `raw_scores_by_condition.xlsx` | Does RAG actually improve responses? What is the cost of safety constraints? |

## How It Works (High Level)

Each script pulls conversation data from the production chatbot database, breaks it into manageable batches, sends each batch to a large language model for analysis, then merges the batch-level findings into a single cohesive report. All intermediate work is saved to disk so that a run can be resumed or its merge step re-executed without re-processing every batch.

## Prerequisites

Python 3.9+ with the following packages:

```
pip install boto3 numpy scipy openpyxl
```

AWS credentials configured (profile or env vars) with access to:

- DynamoDB table `big-red-dog-chat-prod` in `us-east-1`
- Bedrock Runtime in `us-east-1` (models: Claude Sonnet/Opus family)

## Usage

All scripts are run from the repository root:

```bash
python src/data-set-brbc.py          # PII-redacted dataset export (supports --resume)
python src/questions_eval.py         # Topic/category summary
python src/full_eval.py              # Quality evaluation (6 dimensions)
python src/feedback_eval.py          # Feedback rating analysis
python src/replay.py                 # Controlled RAG comparison (4 phases)
```

## License

MIT
