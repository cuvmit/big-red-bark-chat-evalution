---
license: mit
task_categories:
  - question-answering
language:
  - en
tags:
  - veterinary
  - animal-health
  - dog-health
  - chatbot
  - RAG
  - cornell
size_categories:
  - 10K<n<100K
---

# Big Red Bark Chat Q&A Dataset

## Dataset Description

This dataset contains 12,385 question-and-answer pairs collected from **Big Red Bark Chat**, an innovative AI assistant developed at Cornell University that answers questions about dog health (as well as other animal species). While it does not replace professional veterinary advice, it serves as a valuable starting point by searching trusted sources. Big Red Bark Chat is designed to provide quick and reliable answers to canine health questions.

The responses were generated using a Retrieval-Augmented Generation (RAG) pipeline with safety-constrained prompts, powered by Anthropic Claude models (Claude 3.5 Sonnet through Claude 4.6 Sonnet over the dataset's collection period).

## Dataset Structure

The dataset is a JSON array where each record contains two fields:

| Field | Type | Description |
|-------|------|-------------|
| `question` | string | The user's question submitted to Big Red Bark Chat |
| `response` | string | The AI-generated response from the chatbot's RAG pipeline |

### Example

```json
{
  "question": "if my dog was bit by a tick and shows no signs of disease should i still get her tested",
  "response": "Yes, it's a good idea to consider testing your dog even if she's not showing any signs of disease yet. Here's why: ..."
}
```

## Dataset Statistics

| Metric | Value |
|--------|-------|
| Total records | 12,385 |
| Average question length | 126 characters |
| Average response length | 1,596 characters |
| Min question length | 1 character |
| Max question length | 12,417 characters |
| Min response length | 88 characters |
| Max response length | 7,795 characters |
| Records with PII redaction | 403 |

## Topics Covered

The dataset covers a wide range of veterinary and animal health topics, including but not limited to:

- Breed-specific health concerns
- Nutrition and diet (food recommendations, toxic foods, weight management)
- Emergency care and poisoning
- Chronic disease management (kidney disease, cancer, diabetes)
- Preventive care (vaccines, spaying/neutering, tick prevention)
- Behavior and socialization
- Senior pet care
- Dental health
- Dermatology and allergies
- Multi-species questions (cats and other animals are also represented)

## Privacy and PII Handling

Personal identifying information has been redacted from the dataset. Records containing sensitive information use `[REDACTED]` markers in place of names, locations, or other identifying details. A total of 403 records contain at least one redaction marker.

## Generation Details

Responses were produced by a production RAG system with the following characteristics:

- **Models used**: Anthropic Claude family (Claude 3.5 Sonnet v1 through Claude 4.6 Sonnet), selected based on the date the question was answered
- **Retrieval**: Responses are augmented with context retrieved from trusted veterinary sources
- **Safety constraints**: The system prompt enforces safety guidelines including disclaimers about seeking professional veterinary advice and prohibitions on providing specific drug dosages (prompt v3+)
- **Response style**: Answers are structured with headers, bullet points, and bold text for readability; they consistently recommend consulting a veterinarian for specific medical decisions

## Intended Uses

- Evaluating veterinary chatbot response quality
- Training or fine-tuning language models for animal health Q&A
- Studying RAG system output characteristics
- Benchmarking veterinary knowledge in language models
- Analyzing user question patterns in veterinary AI assistants

## Limitations

- Responses reflect the knowledge and capabilities of the underlying models at the time of generation
- The dataset does not include metadata such as timestamps, user ratings, or retrieval context
- Some responses may contain outdated medical information as veterinary guidelines evolve
- The system is designed to be cautious and frequently defers to professional veterinary consultation, which may limit the specificity of answers
- Coverage skews toward dogs, though cat and other species questions are present

## Citation

If you use this dataset, please cite:

```
@misc{big_red_bark_chat_2026,
  title={Big Red Bark Chat Q&A Dataset},
  author={Cornell University},
  year={2026},
  publisher={Hugging Face}
}
```

## License

MIT
