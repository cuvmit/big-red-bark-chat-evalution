import os
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from datetime import datetime

# Increase read timeout to avoid timeouts on large merge calls
bedrock_config = Config(
    read_timeout=300, connect_timeout=10, retries={"max_attempts": 3}
)

# Initialize AWS clients
dynamodb = boto3.client("dynamodb", region_name="us-east-1")
bedrock = boto3.client(
    "bedrock-runtime", region_name="us-east-1", config=bedrock_config
)

# Model config
MODEL_ID = "us.meta.llama3-1-405b-instruct-v1:0"
BATCH_SIZE = 500  # Questions per batch — keeps each request well within token limits


def create_run_directory(base_dir="runs"):
    """
    Creates a timestamped subdirectory for this run's output.
    Returns the path to the created directory.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_dir, f"questions_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run output directory: {run_dir}")
    return run_dir


def fetch_questions_from_dynamodb(table_name, question_attribute_name):
    """
    Scans the entire DynamoDB table using pagination, fetching ONLY the question attribute.
    """
    print(f"Scanning table '{table_name}' for attribute '{question_attribute_name}'...")
    paginator = dynamodb.get_paginator("scan")

    questions = []

    try:
        pages = paginator.paginate(
            TableName=table_name,
            ProjectionExpression="#q",
            ExpressionAttributeNames={"#q": question_attribute_name},
        )

        for page in pages:
            for item in page.get("Items", []):
                if (
                    question_attribute_name in item
                    and "S" in item[question_attribute_name]
                ):
                    questions.append(item[question_attribute_name]["S"])

        print(f"Successfully retrieved {len(questions)} questions.")
        return questions

    except ClientError as e:
        print(f"AWS Error scanning DynamoDB: {e.response['Error']['Message']}")
        raise


def call_bedrock(system_prompt, user_message, max_tokens=4096, retries=2):
    """
    Makes a single Converse API call to Bedrock and returns the text response.
    Retries on empty content responses (e.g. transient filtering or throttling).
    """
    import time

    stop_reason = "unknown"
    for attempt in range(1, retries + 2):  # retries + 1 total attempts
        response = bedrock.converse(
            modelId=MODEL_ID,
            messages=[{"role": "user", "content": [{"text": user_message}]}],
            system=[{"text": system_prompt}],
            inferenceConfig={"maxTokens": max_tokens},
        )

        # Safely extract text from the response
        content = response.get("output", {}).get("message", {}).get("content", [])
        if content and "text" in content[0]:
            return content[0]["text"]

        stop_reason = response.get("stopReason", "unknown")
        print(
            f"    WARNING: Bedrock returned empty content "
            f"(attempt {attempt}/{retries + 1}, stopReason={stop_reason})"
        )

        if attempt <= retries:
            time.sleep(2**attempt)  # Exponential backoff: 2s, 4s

    raise RuntimeError(
        f"Bedrock returned empty content after {retries + 1} attempts. "
        f"stopReason={stop_reason}"
    )


def summarize_batch(batch, batch_num, total_batches):
    """
    Summarizes a single batch of questions (map step).
    """
    formatted = "\n".join([f"- {q}" for q in batch])

    system_prompt = (
        "You are an expert data analyst analyzing chatbot interaction history. "
        "Summarize the topics and themes found in the user questions provided. "
        "Group them into logical categories and note approximate counts for each category. "
        "Be concise but thorough — this summary will be merged with summaries from other batches."
    )

    user_message = (
        f"Here is batch {batch_num} of {total_batches} "
        f"({len(batch)} questions) from our Big Red Bark chatbot:\n\n{formatted}"
    )

    print(f"  Processing batch {batch_num}/{total_batches} ({len(batch)} questions)...")
    return call_bedrock(system_prompt, user_message)


def merge_summaries(batch_summaries, total_questions):
    """
    Merges all batch summaries into one final cohesive summary (reduce step).
    """
    combined = "\n\n---\n\n".join(
        [f"### Batch {i + 1} Summary\n{s}" for i, s in enumerate(batch_summaries)]
    )

    system_prompt = (
        "You are an expert data analyst producing a final report. "
        "You are given multiple partial summaries of chatbot user questions that were analyzed in batches. "
        "Merge them into a single, cohesive topic summary. Combine duplicate categories, "
        "aggregate counts/proportions, identify overall key trends, and produce a polished markdown report. "
        "The final output will be used for the Riney web site."
    )

    user_message = (
        f"Below are {len(batch_summaries)} partial summaries covering {total_questions} total user questions "
        f"from the Big Red Bark chatbot. Please merge them into one unified topic summary:\n\n{combined}"
    )

    print(f"Merging {len(batch_summaries)} batch summaries into final report...")
    return call_bedrock(system_prompt, user_message, max_tokens=4096)


def generate_topic_summary(questions, run_dir):
    """
    Map-reduce approach: summarize questions in batches, then merge batch summaries.
    Each batch result is saved to disk immediately so data is never lost.
    """
    # Split questions into batches
    batches = [
        questions[i : i + BATCH_SIZE] for i in range(0, len(questions), BATCH_SIZE)
    ]
    total_batches = len(batches)
    print(
        f"Split {len(questions)} questions into {total_batches} batches of up to {BATCH_SIZE}."
    )

    # Map step: summarize each batch, saving results as we go
    batch_summaries = []
    for idx, batch in enumerate(batches, start=1):
        try:
            summary = summarize_batch(batch, idx, total_batches)
            batch_summaries.append(summary)

            # Save batch result immediately so it's never lost
            batch_file = os.path.join(run_dir, f"batch_{idx:03d}.md")
            with open(batch_file, "w", encoding="utf-8") as f:
                f.write(summary)
            print(f"  Saved batch {idx} result to '{batch_file}'")

        except ClientError as e:
            print(f"  ERROR on batch {idx}: {e.response['Error']['Message']}")
            raise

    # Reduce step: merge all batch summaries into one
    final_summary = merge_summaries(batch_summaries, len(questions))
    return final_summary


def load_batch_results(run_dir):
    """
    Loads previously saved batch results from a run directory.
    Useful for re-running the merge step if it previously timed out.
    """
    batch_files = sorted(
        [f for f in os.listdir(run_dir) if f.startswith("batch_") and f.endswith(".md")]
    )
    summaries = []
    for bf in batch_files:
        with open(os.path.join(run_dir, bf), "r", encoding="utf-8") as f:
            summaries.append(f.read())
    print(f"Loaded {len(summaries)} batch results from '{run_dir}'")
    return summaries


if __name__ == "__main__":
    # --- CONFIGURATION ---
    TABLE_NAME = "big-red-dog-chat-prod"
    QUESTION_ATTR = "user_question"
    OUTPUT_FILE = "brbc_topic_summary.md"
    # ---------------------

    try:
        # Create a timestamped run directory
        run_dir = create_run_directory()

        # 1. Fetch data from DynamoDB
        all_questions = fetch_questions_from_dynamodb(TABLE_NAME, QUESTION_ATTR)

        if not all_questions:
            print("No questions found in the table. Exiting.")
        else:
            # 2. Map-reduce summarization (batch results saved to run_dir)
            final_summary = generate_topic_summary(all_questions, run_dir)

            # 3. Save final merged result
            final_file = os.path.join(run_dir, OUTPUT_FILE)
            with open(final_file, "w", encoding="utf-8") as f:
                f.write(final_summary)

            # Also save to the top-level for convenience
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                f.write(final_summary)

            print(f"\nDone! Topic summary saved to '{final_file}' and '{OUTPUT_FILE}'.")

    except Exception as e:
        print(f"\nScript failed: {e}")
        print("Batch results saved so far are preserved in the run directory.")
        print(
            "You can re-run the merge step by loading batch files from the run directory."
        )
