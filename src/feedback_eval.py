import os
import csv
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from datetime import datetime

# Increase read timeout to avoid timeouts on large calls
bedrock_config = Config(read_timeout=300, connect_timeout=10, retries={"max_attempts": 3})

# Initialize AWS clients
dynamodb = boto3.client("dynamodb", region_name="us-east-1")
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1", config=bedrock_config)

# Model config
MODEL_ID = "global.anthropic.claude-opus-4-7"


def create_run_directory(base_dir="runs"):
    """
    Creates a timestamped subdirectory for this run's output.
    Returns the path to the created directory.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_dir, f"feedback_eval_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run output directory: {run_dir}")
    return run_dir


def fetch_feedback_data(table_name, question_attr, response_attr, rating_attr, datetime_attr):
    """
    Scans the entire DynamoDB table using pagination, fetching question, response,
    feedback_rating, and date_time attributes.
    Returns a list of dicts with those keys. Only includes entries that have a rating.
    """
    print(f"Scanning table '{table_name}' for feedback data...")
    paginator = dynamodb.get_paginator("scan")

    records = []

    try:
        pages = paginator.paginate(
            TableName=table_name,
            ProjectionExpression="#q, #r, #fr, #dt",
            ExpressionAttributeNames={
                "#q": question_attr,
                "#r": response_attr,
                "#fr": rating_attr,
                "#dt": datetime_attr,
            },
        )

        for page in pages:
            for item in page.get("Items", []):
                # Extract values from DynamoDB typed format
                question = item.get(question_attr, {}).get("S")
                response = item.get(response_attr, {}).get("S")
                # Rating could be stored as N (number) or S (string)
                rating_val = item.get(rating_attr, {})
                rating = rating_val.get("N") or rating_val.get("S")
                dt = item.get(datetime_attr, {}).get("S")

                # Only include entries that have a feedback rating
                if rating:
                    records.append({
                        "question": question or "",
                        "response": response or "",
                        "rating": rating,
                        "date_time": dt or "",
                    })

        print(f"Successfully retrieved {len(records)} entries with feedback ratings.")
        return records

    except ClientError as e:
        print(f"AWS Error scanning DynamoDB: {e.response['Error']['Message']}")
        raise


def write_csv(records, run_dir):
    """
    Writes the raw feedback data to a CSV file in the run directory.
    Columns: question, answer, rating, date_time
    """
    csv_path = os.path.join(run_dir, "feedback_data.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(["question", "answer", "rating", "date_time"])
        for record in records:
            writer.writerow([
                record["question"],
                record["response"],
                record["rating"],
                record["date_time"],
            ])
    print(f"Raw data written to '{csv_path}' ({len(records)} rows)")
    return csv_path


def call_bedrock(system_prompt, user_message, max_tokens=8192):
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


def build_analysis_payload(records):
    """
    Builds a formatted text payload of all feedback records for the LLM to analyze.
    """
    lines = []
    for r in records:
        lines.append(
            f"Date: {r['date_time']} | Rating: {r['rating']}/5\n"
            f"Question: {r['question']}\n"
            f"Answer: {r['response']}\n"
        )
    return "\n---\n".join(lines)


def analyze_feedback(records, run_dir):
    """
    Sends all feedback data to Opus for comprehensive analysis.
    If data is too large, batches and merges.
    """
    # For very large datasets, we batch to avoid token limits
    BATCH_SIZE = 100
    batches = [records[i:i + BATCH_SIZE] for i in range(0, len(records), BATCH_SIZE)]

    system_prompt = (
        "You are an expert data analyst evaluating user feedback for the Big Red Bark chatbot "
        "(a university services chatbot at Cornell University). "
        "You are given chatbot interactions that include the user's question, the chatbot's response, "
        "a user satisfaction rating (1-5 scale, where 5 is excellent), and a timestamp.\n\n"
        "Produce a comprehensive analysis report covering:\n\n"
        "1. **Executive Summary** — High-level findings in 2-3 sentences\n\n"
        "2. **Rating Statistics**\n"
        "   - Total number of rated interactions\n"
        "   - Overall average rating\n"
        "   - Rating distribution (count and percentage for each 1-5 value)\n"
        "   - Median rating\n\n"
        "3. **Trends Over Time**\n"
        "   - How ratings have changed over time (by week or month depending on data span)\n"
        "   - Any notable spikes or dips in satisfaction\n"
        "   - Volume of feedback over time\n\n"
        "4. **Analysis of Low-Rated Interactions (1-2 stars)**\n"
        "   - Common themes in questions that received low ratings\n"
        "   - Patterns in the responses that users found unsatisfactory\n"
        "   - Specific examples of problematic responses\n\n"
        "5. **Analysis of High-Rated Interactions (4-5 stars)**\n"
        "   - What the chatbot does well\n"
        "   - Types of questions where it excels\n\n"
        "6. **Topic-Based Analysis**\n"
        "   - Average rating by question topic/category\n"
        "   - Which topics need the most improvement\n\n"
        "7. **Actionable Recommendations**\n"
        "   - Prioritized list of specific improvements\n"
        "   - Quick wins vs. longer-term improvements\n"
        "   - Suggested knowledge base gaps to fill\n\n"
        "Format the output as polished markdown suitable for stakeholder review."
    )

    if len(batches) == 1:
        # Small enough to send all at once
        payload = build_analysis_payload(records)
        user_message = (
            f"Here are {len(records)} user feedback entries from the Big Red Bark chatbot. "
            f"Please analyze this data and produce a comprehensive report:\n\n{payload}"
        )
        print(f"Sending {len(records)} records to Opus for analysis...")
        report = call_bedrock(system_prompt, user_message)
    else:
        # Batch analysis then merge
        batch_analyses = []
        for idx, batch in enumerate(batches, start=1):
            payload = build_analysis_payload(batch)
            user_message = (
                f"Here is batch {idx} of {len(batches)} ({len(batch)} entries) of user feedback "
                f"from the Big Red Bark chatbot. Analyze this batch and provide a partial summary "
                f"covering rating stats, themes in low/high ratings, and notable patterns:\n\n{payload}"
            )
            print(f"  Analyzing batch {idx}/{len(batches)} ({len(batch)} entries)...")
            analysis = call_bedrock(system_prompt, user_message)
            batch_analyses.append(analysis)

            # Save batch result
            batch_file = os.path.join(run_dir, f"batch_{idx:03d}.md")
            with open(batch_file, "w", encoding="utf-8") as f:
                f.write(analysis)
            print(f"  Saved batch {idx} analysis to '{batch_file}'")

        # Merge all batch analyses
        combined = "\n\n---\n\n".join(
            [f"### Batch {i+1} Analysis\n{a}" for i, a in enumerate(batch_analyses)]
        )
        merge_system = (
            "You are an expert data analyst producing a final consolidated report. "
            "You are given multiple partial analyses of chatbot user feedback. "
            "Merge them into a single, cohesive final report following the same structure. "
            "Aggregate all statistics, combine trends, unify recommendations, "
            "and produce a polished markdown report suitable for stakeholder review."
        )
        merge_message = (
            f"Below are {len(batch_analyses)} partial analyses covering {len(records)} total "
            f"user feedback entries. Please merge them into one unified report:\n\n{combined}"
        )
        print(f"Merging {len(batch_analyses)} batch analyses into final report...")
        report = call_bedrock(merge_system, merge_message)

    return report


if __name__ == "__main__":
    # --- CONFIGURATION ---
    TABLE_NAME = "big-red-dog-chat-prod"
    QUESTION_ATTR = "user_question"
    RESPONSE_ATTR = "response"
    RATING_ATTR = "feedback_rating"
    DATETIME_ATTR = "date_time"
    OUTPUT_FILE = "brbc_feedback_analysis.md"
    # ---------------------

    try:
        # Create a timestamped run directory
        run_dir = create_run_directory()

        # 1. Fetch feedback data from DynamoDB
        records = fetch_feedback_data(
            TABLE_NAME, QUESTION_ATTR, RESPONSE_ATTR, RATING_ATTR, DATETIME_ATTR
        )

        if not records:
            print("No entries with feedback ratings found in the table. Exiting.")
        else:
            # 2. Write raw CSV data
            write_csv(records, run_dir)

            # 3. Send to Opus for analysis
            report = analyze_feedback(records, run_dir)

            # 4. Save final report
            final_file = os.path.join(run_dir, OUTPUT_FILE)
            with open(final_file, "w", encoding="utf-8") as f:
                f.write(report)

            # Also save to top-level for convenience
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                f.write(report)

            print(f"\nDone! Feedback analysis saved to '{final_file}' and '{OUTPUT_FILE}'.")

    except Exception as e:
        print(f"\nScript failed: {e}")
        print("Any batch results saved so far are preserved in the run directory.")
