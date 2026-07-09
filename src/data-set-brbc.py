import json
import time
import sys
import boto3
from concurrent.futures import ThreadPoolExecutor, as_completed
from botocore.exceptions import ClientError
from botocore.config import Config as BotoConfig
from datetime import datetime
from pathlib import Path

# Initialize AWS clients
dynamodb = boto3.client("dynamodb", region_name="us-east-1")

# Bedrock client with higher connection pool for concurrency
bedrock_config = BotoConfig(
    region_name="us-east-1",
    retries={"max_attempts": 0},  # We handle retries ourselves
    max_pool_connections=60,
)
bedrock = boto3.client("bedrock-runtime", config=bedrock_config)

# --- CONFIGURATION ---
TABLE_NAME = "big-red-dog-chat-prod"
QUESTION_ATTR = "user_question"
RESPONSE_ATTR = "response"
REDACTION_MODEL_ID = "global.anthropic.claude-opus-4-7"
MAX_RETRIES = 5
RETRY_DELAY_SECONDS = 2
BATCH_SIZE = 100  # Records per batch
MAX_WORKERS = 50  # Concurrent threads per batch
# ---------------------


def create_run_directory(base_dir="runs"):
    """Creates a timestamped subdirectory for this run's output."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(base_dir) / f"dataset_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run output directory: {run_dir}")
    return run_dir


def find_latest_run_directory(base_dir="runs"):
    """Finds the most recent dataset run directory that has a checkpoint file."""
    base = Path(base_dir)
    if not base.exists():
        return None
    dataset_dirs = sorted(base.glob("dataset_*"), reverse=True)
    for d in dataset_dirs:
        if (d / "brbc_checkpoint.json").exists():
            return d
    return None

REDACTION_SYSTEM_PROMPT = """You are a PII redaction specialist. Your job is to identify and redact personally identifiable information (PII) from veterinary chatbot question-and-answer pairs.

You must redact the following types of PII by replacing them with [REDACTED]:
- Person names (first names, last names, full names)
- Street addresses and mailing addresses
- Email addresses
- Phone numbers
- Social Security Numbers
- Specific business/clinic names that could identify a real location (e.g., "Smith Animal Hospital")
- Any other information that could identify a specific individual or their location

Do NOT redact:
- Generic terms like "your veterinarian", "the vet", "a clinic"
- Dog breed names, even if they look like proper nouns (e.g., "German Shepherd", "Golden Retriever")
- City or state names used in general context (e.g., "common in the Northeast")
- Medical terminology, drug names, or product brand names
- General references to organizations (e.g., "the AKC", "the ASPCA")

Respond with ONLY a JSON object in this exact format:
{"question": "<the question with PII redacted>", "response": "<the response with PII redacted>", "had_pii": true/false, "pii_types": ["list", "of", "types", "found"]}

If there is no PII to redact, return the original text unchanged with "had_pii": false and "pii_types": [].

IMPORTANT: Return ONLY the JSON object. No explanation, no markdown formatting, no code blocks."""


def redact_with_ai(question, response):
    """
    Uses Claude (Opus) via Bedrock to intelligently redact PII from a Q&A pair.
    Returns a dict with redacted question, response, whether PII was found, and types.
    """
    user_message = f"""Please review this veterinary chatbot Q&A pair and redact any PII:

QUESTION:
{question}

RESPONSE:
{response}"""

    for attempt in range(MAX_RETRIES):
        try:
            result = bedrock.converse(
                modelId=REDACTION_MODEL_ID,
                messages=[{"role": "user", "content": [{"text": user_message}]}],
                system=[{"text": REDACTION_SYSTEM_PROMPT}],
                inferenceConfig={"maxTokens": 8192},
            )

            output_text = result["output"]["message"]["content"][0]["text"]

            # Parse the JSON response
            # Strip any markdown code fences if the model adds them despite instructions
            cleaned = output_text.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1]
                if cleaned.endswith("```"):
                    cleaned = cleaned[: cleaned.rfind("```")]
                cleaned = cleaned.strip()

            parsed = json.loads(cleaned)

            return {
                "question": parsed["question"],
                "response": parsed["response"],
                "had_pii": parsed.get("had_pii", False),
                "pii_types": parsed.get("pii_types", []),
            }

        except ClientError as e:
            error_code = e.response["Error"]["Code"]

            if error_code in (
                "ThrottlingException",
                "ServiceUnavailableException",
                "ModelTimeoutException",
            ) and attempt < MAX_RETRIES - 1:
                wait_time = RETRY_DELAY_SECONDS * (2**attempt)
                time.sleep(wait_time)
                continue
            raise
        except (json.JSONDecodeError, KeyError) as e:
            if attempt < MAX_RETRIES - 1:
                print(f"    Parse error ({e}), retrying...")
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            # On final attempt, return originals unchanged and flag the error
            print(f"    WARNING: Could not parse AI response after {MAX_RETRIES} attempts")
            return {
                "question": question,
                "response": response,
                "had_pii": False,
                "pii_types": [],
                "error": str(e),
            }


def fetch_qa_pairs_from_dynamodb(table_name, question_attr, response_attr):
    """
    Scans the entire DynamoDB table using pagination, fetching the question and response attributes.
    Returns a list of dicts with 'question' and 'response' keys.
    """
    print(
        f"Scanning table '{table_name}' for attributes '{question_attr}' and '{response_attr}'..."
    )
    paginator = dynamodb.get_paginator("scan")

    pairs = []

    try:
        pages = paginator.paginate(
            TableName=table_name,
            ProjectionExpression="#q, #r",
            ExpressionAttributeNames={"#q": question_attr, "#r": response_attr},
        )

        for page in pages:
            for item in page.get("Items", []):
                question = None
                response = None

                if question_attr in item and "S" in item[question_attr]:
                    question = item[question_attr]["S"]
                if response_attr in item and "S" in item[response_attr]:
                    response = item[response_attr]["S"]

                # Only include pairs where both question and response exist
                if question and response:
                    pairs.append({"question": question, "response": response})

        print(f"Successfully retrieved {len(pairs)} question-response pairs.")
        return pairs

    except ClientError as e:
        print(f"AWS Error scanning DynamoDB: {e.response['Error']['Message']}")
        raise


def process_and_redact(pairs, checkpoint_file, start_from=0):
    """
    Processes all Q&A pairs in batches using threading, with checkpointing.
    Uses AI to redact PII from both questions and responses.
    Returns:
        - clean_dataset: list of redacted Q&A pairs (for HuggingFace)
        - redacted_records: list of records that had PII removed (for audit)
    """
    clean_dataset = [None] * len(pairs)
    redacted_records = []
    errors = []

    # Load checkpoint if resuming
    if start_from > 0:
        checkpoint = load_checkpoint(checkpoint_file)
        if checkpoint:
            clean_dataset = checkpoint["clean_dataset"] + [None] * (
                len(pairs) - len(checkpoint["clean_dataset"])
            )
            redacted_records = checkpoint["redacted_records"]
            print(f"  Resumed from checkpoint at record {start_from}")

    total = len(pairs)
    batches = [
        (i, min(i + BATCH_SIZE, total))
        for i in range(start_from, total, BATCH_SIZE)
    ]

    print(
        f"  {len(batches)} batches of up to {BATCH_SIZE} records, "
        f"{MAX_WORKERS} concurrent workers per batch"
    )

    for batch_num, (batch_start, batch_end) in enumerate(batches, 1):
        batch_pairs = [
            (idx, pairs[idx]) for idx in range(batch_start, batch_end)
        ]
        batch_redacted = []
        batch_errors = []

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_to_idx = {
                executor.submit(redact_with_ai, pair["question"], pair["response"]): idx
                for idx, pair in batch_pairs
            }

            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    result = future.result()
                except Exception as e:
                    # Unrecoverable error - keep original
                    result = {
                        "question": pairs[idx]["question"],
                        "response": pairs[idx]["response"],
                        "had_pii": False,
                        "pii_types": [],
                        "error": str(e),
                    }

                clean_dataset[idx] = {
                    "question": result["question"],
                    "response": result["response"],
                }

                if result["had_pii"]:
                    batch_redacted.append(
                        {
                            "index": idx,
                            "original_question": pairs[idx]["question"],
                            "original_response": pairs[idx]["response"],
                            "redacted_question": result["question"],
                            "redacted_response": result["response"],
                            "pii_types": result["pii_types"],
                        }
                    )

                if "error" in result:
                    batch_errors.append({"index": idx, "error": result["error"]})

        redacted_records.extend(batch_redacted)
        errors.extend(batch_errors)

        # Progress update
        processed = batch_end
        pct = (processed / total) * 100
        print(
            f"  Batch {batch_num}/{len(batches)} complete | "
            f"{processed}/{total} ({pct:.1f}%) | "
            f"PII found: {len(redacted_records)} | Errors: {len(errors)}"
        )

        # Save checkpoint after each batch
        save_checkpoint(
            {
                "last_processed_index": batch_end,
                "clean_dataset": [d for d in clean_dataset if d is not None],
                "redacted_records": redacted_records,
                "timestamp": datetime.now().isoformat(),
            },
            checkpoint_file,
        )

    if errors:
        print(
            f"\n  WARNING: {len(errors)} records had processing errors (kept unchanged)"
        )

    return clean_dataset, redacted_records


def save_checkpoint(data, checkpoint_file):
    """Save progress checkpoint to disk."""
    with open(checkpoint_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def load_checkpoint(checkpoint_file):
    """Load checkpoint from disk if it exists."""
    path = Path(checkpoint_file)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


if __name__ == "__main__":
    try:
        print("=" * 60)
        print("Big Red Bark Chatbot - Dataset Export for HuggingFace")
        print("  PII Redaction via Claude (AI-based, batched)")
        print("=" * 60)
        print()

        # Determine run directory: resume previous or create new
        start_from = 0
        if "--resume" in sys.argv:
            run_dir = find_latest_run_directory()
            if run_dir is None:
                print("No previous run with checkpoint found. Starting fresh.\n")
                run_dir = create_run_directory()
            else:
                print(f"Resuming run: {run_dir}")
        else:
            run_dir = create_run_directory()

        output_file = run_dir / "brbc_dataset.json"
        redacted_log_file = run_dir / "brbc_redacted_records.json"
        checkpoint_file = run_dir / "brbc_checkpoint.json"

        # Check for existing checkpoint to resume from
        checkpoint = load_checkpoint(checkpoint_file)
        if checkpoint:
            start_from = checkpoint["last_processed_index"]
            print(f"Found checkpoint: {start_from} records already processed.")
            print(f"  Checkpoint timestamp: {checkpoint['timestamp']}\n")

        # 1. Fetch data from DynamoDB
        all_pairs = fetch_qa_pairs_from_dynamodb(
            TABLE_NAME, QUESTION_ATTR, RESPONSE_ATTR
        )

        if not all_pairs:
            print("No question-response pairs found in the table. Exiting.")
        else:
            remaining = len(all_pairs) - start_from
            print(f"\nRedacting PII from {remaining} remaining records using AI...")
            print(f"  Model: {REDACTION_MODEL_ID}")
            print(f"  Batch size: {BATCH_SIZE} | Workers: {MAX_WORKERS}")
            start_time = time.time()

            clean_dataset, redacted_records = process_and_redact(
                all_pairs, checkpoint_file, start_from=start_from
            )

            elapsed = time.time() - start_time
            records_per_sec = remaining / elapsed if elapsed > 0 else 0
            print(f"\n  Redaction complete in {elapsed:.1f}s ({records_per_sec:.1f} records/sec)")

            # 3. Save clean dataset (HuggingFace-ready JSON)
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(clean_dataset, f, indent=2, ensure_ascii=False)
            print(f"\nClean dataset saved to '{output_file}'")
            print(f"  Total records: {len(clean_dataset)}")

            # 4. Save redacted records log
            redacted_output = {
                "summary": {
                    "total_records_processed": len(all_pairs),
                    "records_with_pii_redacted": len(redacted_records),
                    "redaction_rate": f"{(len(redacted_records) / len(all_pairs) * 100):.1f}%",
                    "model_used": REDACTION_MODEL_ID,
                    "processing_time_seconds": round(elapsed, 1),
                    "export_timestamp": datetime.now().isoformat(),
                },
                "redacted_records": redacted_records,
            }

            with open(redacted_log_file, "w", encoding="utf-8") as f:
                json.dump(redacted_output, f, indent=2, ensure_ascii=False)
            print(f"  Redacted records log saved to '{redacted_log_file}'")
            print(f"  Records with PII redacted: {len(redacted_records)}")
            print(
                f"  Redaction rate: "
                f"{(len(redacted_records) / len(all_pairs) * 100):.1f}%"
            )

            # 5. Clean up checkpoint on successful completion
            if checkpoint_file.exists():
                checkpoint_file.unlink()
                print(f"\n  Checkpoint file removed (run completed successfully)")

            print("\nDone!")

    except KeyboardInterrupt:
        print("\n\nInterrupted! Progress has been saved to checkpoint.")
        print(f"  Re-run with --resume to continue from where you left off.")
    except Exception as e:
        print(f"\nScript failed: {e}")
        print(f"  Progress has been saved to checkpoint. Re-run with --resume to continue.")
        raise
