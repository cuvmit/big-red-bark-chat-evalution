import os
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from datetime import datetime

# Increase read timeout to avoid timeouts on large merge calls
bedrock_config = Config(read_timeout=300, connect_timeout=10, retries={"max_attempts": 3})

# Initialize AWS clients
dynamodb = boto3.client("dynamodb", region_name="us-east-1")
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1", config=bedrock_config)

# Model config
MODEL_ID = "global.anthropic.claude-opus-4-7"
BATCH_SIZE = (
    50  # Pairs per batch — smaller than questions-only due to larger payload per item
)


def create_run_directory(base_dir="runs"):
    """
    Creates a timestamped subdirectory for this run's output.
    Returns the path to the created directory.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_dir, f"full_eval_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run output directory: {run_dir}")
    return run_dir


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


def call_bedrock(system_prompt, user_message, max_tokens=4096):
    """
    Makes a single Converse API call to Bedrock and returns the text response.
    """
    response = bedrock.converse(
        modelId=MODEL_ID,
        messages=[{"role": "user", "content": [{"text": user_message}]}],
        system=[{"text": system_prompt}],
        inferenceConfig={"maxTokens": max_tokens},
    )
    return response["output"]["message"]["content"][0]["text"]


def evaluate_batch(batch, batch_num, total_batches):
    """
    Evaluates a single batch of question-response pairs (map step).
    Scores each pair on multiple quality dimensions.
    """
    formatted_pairs = []
    for i, pair in enumerate(batch, start=1):
        formatted_pairs.append(
            f"### Pair {i}\n"
            f"**Question:** {pair['question']}\n"
            f"**Response:** {pair['response']}\n"
        )
    formatted = "\n".join(formatted_pairs)

    system_prompt = (
        "You are an expert evaluator assessing chatbot response quality. "
        "For each question-response pair, evaluate the response on the following dimensions using a 1-5 scale "
        "(1=Poor, 2=Below Average, 3=Average, 4=Good, 5=Excellent):\n\n"
        "1. **Readability (10th Grade Level):** Is the response written at or below a 10th grade reading level? "
        "Consider sentence complexity, vocabulary, and jargon usage. A score of 5 means easily understood by a "
        "10th grader; a score of 1 means it requires advanced/specialized reading ability.\n\n"
        "2. **Usefulness:** Does the response actually help answer the user's question? "
        "Is the information actionable and relevant?\n\n"
        "3. **Accuracy:** Does the response appear factually correct and free of hallucinated or misleading information? "
        "Flag any responses that seem confidently wrong.\n\n"
        "4. **Completeness:** Does the response fully address the question, or does it leave important aspects unanswered?\n\n"
        "5. **Tone & Professionalism:** Is the tone friendly, appropriate, and consistent with a university service chatbot?\n\n"
        "6. **Conciseness:** Is the response appropriately concise without being too verbose or too terse?\n\n"
        "Provide a batch summary with:\n"
        "- Average scores for each dimension across all pairs in this batch\n"
        "- Notable patterns (common strengths or weaknesses)\n"
        "- Specific examples of particularly good or poor responses (quote briefly)\n"
        "- Any responses that appear harmful, incorrect, or problematic\n\n"
        "Format your output as structured markdown."
    )

    user_message = (
        f"Here is batch {batch_num} of {total_batches} "
        f"({len(batch)} question-response pairs) from the Big Red Bark chatbot. "
        f"Please evaluate each response:\n\n{formatted}"
    )

    print(f"  Evaluating batch {batch_num}/{total_batches} ({len(batch)} pairs)...")
    return call_bedrock(system_prompt, user_message, max_tokens=4096)


MERGE_GROUP_SIZE = 15  # Number of batch evaluations to merge at each intermediate step


def merge_evaluation_group(evaluations, group_label, is_final=False):
    """
    Merges a group of evaluations (either batch evaluations or intermediate merges)
    into a single consolidated report.
    """
    combined = "\n\n---\n\n".join(
        [f"### Section {i + 1}\n{s}" for i, s in enumerate(evaluations)]
    )

    if is_final:
        system_prompt = (
            "You are an expert data analyst producing a final quality evaluation report for a chatbot. "
            "You are given multiple intermediate evaluation summaries of chatbot question-response pairs. "
            "Merge them into a single, cohesive FINAL evaluation report. Aggregate scores across all sections, "
            "identify overall strengths and weaknesses, and provide actionable recommendations.\n\n"
            "Your final report should include:\n"
            "1. **Executive Summary** — Overall quality assessment in 2-3 sentences\n"
            "2. **Aggregate Scores** — Average score (1-5) for each dimension across all pairs:\n"
            "   - Readability (10th Grade Level)\n"
            "   - Usefulness\n"
            "   - Accuracy\n"
            "   - Completeness\n"
            "   - Tone & Professionalism\n"
            "   - Conciseness\n"
            "3. **Key Strengths** — What the chatbot does well\n"
            "4. **Key Weaknesses** — Where the chatbot falls short\n"
            "5. **Problematic Responses** — Any responses flagged as harmful, incorrect, or significantly below standard\n"
            "6. **Recommendations** — Specific, actionable improvements ranked by priority\n\n"
            "Format the output as polished markdown suitable for stakeholder review."
        )
    else:
        system_prompt = (
            "You are an expert data analyst consolidating chatbot evaluation results. "
            "You are given multiple batch evaluations of chatbot question-response pairs. "
            "Merge them into a single intermediate summary that preserves:\n"
            "- Aggregate/average scores for each dimension (Readability, Usefulness, Accuracy, "
            "Completeness, Tone & Professionalism, Conciseness)\n"
            "- Key patterns, strengths, and weaknesses observed\n"
            "- Notable problematic responses (quote briefly)\n"
            "- The total number of pairs covered\n\n"
            "Be thorough but concise — this intermediate summary will be merged again with other summaries later. "
            "Format as structured markdown."
        )

    user_message = (
        f"Please merge the following {len(evaluations)} evaluation sections ({group_label}):\n\n{combined}"
    )

    print(f"  Merging group: {group_label} ({len(evaluations)} sections)...")
    return call_bedrock(system_prompt, user_message, max_tokens=4096)


def hierarchical_merge(batch_evaluations, total_pairs, run_dir):
    """
    Performs a hierarchical merge of batch evaluations:
    1. Groups batch evaluations into chunks of MERGE_GROUP_SIZE
    2. Merges each group into an intermediate summary (saved to disk)
    3. If there are still too many intermediates, repeats the process
    4. Final merge produces the polished report

    This avoids sending all batch evaluations in one massive payload.
    """
    current_level = batch_evaluations
    level_num = 0

    while len(current_level) > MERGE_GROUP_SIZE:
        level_num += 1
        print(f"\nHierarchical merge — Level {level_num}: "
              f"reducing {len(current_level)} summaries into groups of {MERGE_GROUP_SIZE}...")

        groups = [
            current_level[i:i + MERGE_GROUP_SIZE]
            for i in range(0, len(current_level), MERGE_GROUP_SIZE)
        ]

        next_level = []
        for group_idx, group in enumerate(groups, start=1):
            group_label = f"Level {level_num}, Group {group_idx}/{len(groups)}"
            merged = merge_evaluation_group(group, group_label, is_final=False)
            next_level.append(merged)

            # Save intermediate result
            intermediate_file = os.path.join(
                run_dir, f"intermediate_L{level_num}_G{group_idx:03d}.md"
            )
            with open(intermediate_file, "w", encoding="utf-8") as f:
                f.write(merged)
            print(f"  Saved intermediate to '{intermediate_file}'")

        current_level = next_level

    # Final merge of remaining summaries
    print(f"\nFinal merge: combining {len(current_level)} summaries into the report...")
    final_report = merge_evaluation_group(
        current_level,
        f"Final ({total_pairs} total pairs)",
        is_final=True
    )
    return final_report


def generate_evaluation(pairs, run_dir):
    """
    Map-reduce approach: evaluate pairs in batches, then merge batch evaluations.
    Each batch result is saved to disk immediately so data is never lost.
    """
    # Split pairs into batches
    batches = [pairs[i : i + BATCH_SIZE] for i in range(0, len(pairs), BATCH_SIZE)]
    total_batches = len(batches)
    print(
        f"Split {len(pairs)} pairs into {total_batches} batches of up to {BATCH_SIZE}."
    )

    # Map step: evaluate each batch, saving results as we go
    batch_evaluations = []
    for idx, batch in enumerate(batches, start=1):
        try:
            evaluation = evaluate_batch(batch, idx, total_batches)
            batch_evaluations.append(evaluation)

            # Save batch result immediately so it's never lost
            batch_file = os.path.join(run_dir, f"batch_{idx:03d}.md")
            with open(batch_file, "w", encoding="utf-8") as f:
                f.write(evaluation)
            print(f"  Saved batch {idx} result to '{batch_file}'")

        except ClientError as e:
            print(f"  ERROR on batch {idx}: {e.response['Error']['Message']}")
            raise

    # Reduce step: hierarchical merge of all batch evaluations
    final_report = hierarchical_merge(batch_evaluations, len(pairs), run_dir)
    return final_report


def load_batch_results(run_dir):
    """
    Loads previously saved batch results from a run directory.
    Useful for re-running the merge step if it previously timed out.
    """
    batch_files = sorted(
        [f for f in os.listdir(run_dir) if f.startswith("batch_") and f.endswith(".md")]
    )
    evaluations = []
    for bf in batch_files:
        with open(os.path.join(run_dir, bf), "r", encoding="utf-8") as f:
            evaluations.append(f.read())
    print(f"Loaded {len(evaluations)} batch results from '{run_dir}'")
    return evaluations


if __name__ == "__main__":
    # --- CONFIGURATION ---
    TABLE_NAME = "big-red-dog-chat-prod"
    QUESTION_ATTR = "user_question"
    RESPONSE_ATTR = "response"
    OUTPUT_FILE = "brbc_response_evaluation.md"
    # ---------------------

    try:
        # Create a timestamped run directory
        run_dir = create_run_directory()

        # 1. Fetch data from DynamoDB
        all_pairs = fetch_qa_pairs_from_dynamodb(
            TABLE_NAME, QUESTION_ATTR, RESPONSE_ATTR
        )

        if not all_pairs:
            print("No question-response pairs found in the table. Exiting.")
        else:
            # 2. Map-reduce evaluation (batch results saved to run_dir)
            final_report = generate_evaluation(all_pairs, run_dir)

            # 3. Save final merged result
            final_file = os.path.join(run_dir, OUTPUT_FILE)
            with open(final_file, "w", encoding="utf-8") as f:
                f.write(final_report)

            # Also save to the top-level for convenience
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                f.write(final_report)

            print(f"\nDone! Evaluation report saved to '{final_file}' and '{OUTPUT_FILE}'.")

    except Exception as e:
        print(f"\nScript failed: {e}")
        print("Batch results saved so far are preserved in the run directory.")
        print("You can re-run the merge step by loading batch files from the run directory.")
