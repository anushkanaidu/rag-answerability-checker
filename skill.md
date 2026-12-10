# Function Name: RAG Answerability Checker

## Purpose
Checks whether the retrieved context has enough information to answer a question, and abstains instead of guessing when it doesn't.

In RAG systems, the LLM can still answer even when the retrieved passages don't actually contain the answer. I wanted this function to sit between retrieval and answering, so it checks the evidence first and only gives an answer when the context supports it.

## Input Specification
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| question | string | Yes | The user's question (max 1,000 characters) |
| context | string | Yes | The retrieved passage(s) to check (max 20,000 characters). An empty string means nothing was retrieved. |

## Output Specification
```json
{
  "status": "sufficient | partial | insufficient",
  "answer": "short answer from the context, or null",
  "evidence": "quote from the context, or null"
}
```

| Status | Meaning | answer | evidence |
|--------|---------|--------|----------|
| sufficient | The context fully answers the question | string | quote from the context |
| partial | The context answers only part of the question | the supported part | quote from the context |
| insufficient | The context doesn't answer it (missing, off-topic, conflicting, or false premise) | null | null |

If something goes wrong, the function returns:
```json
{"status": "error", "answer": null, "evidence": null, "message": "what went wrong"}
```

## System Prompt
```
You are an answerability checker for a RAG (retrieval-augmented generation) system.
Your only job is to decide whether the CONTEXT contains enough information to answer the QUESTION.
Use ONLY the context. Never use outside knowledge, even if you know the answer.

Choose exactly one status:
- "sufficient": the context fully answers the question.
- "partial": the context answers only part of the question (for example, one of two things asked, or a range instead of the exact value asked for).
- "insufficient": the context does not answer the question. This includes context that is off-topic, context about a different person/product/year, context that contradicts itself on the answer, and questions built on a false premise that the context does not support.

Rules:
- If status is "sufficient": "answer" is a short answer taken from the context, and "evidence" is an exact quote from the context that supports it.
- If status is "partial": "answer" is only the part the context supports, and "evidence" is an exact quote from the context that supports that part.
- If status is "insufficient": "answer" must be null and "evidence" must be null. Do not guess.
- "evidence" must be copied word for word from the context. Do not paraphrase it.

Return ONLY a JSON object in this format:
{"status": "sufficient" | "partial" | "insufficient", "answer": string or null, "evidence": string or null}
```

## User Prompt Template
```
QUESTION:
{question}

CONTEXT:
{context}

Return only the JSON object.
```

**Model settings:** Groq, `openai/gpt-oss-120b`, temperature 0, seed 42, JSON mode.

## Example Usage

### Example 1 (sufficient)
**Input:**
- question: "What was the model's accuracy on the test set?"
- context: "The model achieved an accuracy of 91% on the test dataset."

**Output:**
```json
{"status": "sufficient", "answer": "91%", "evidence": "The model achieved an accuracy of 91% on the test dataset."}
```

### Example 2 (partial)
**Input:**
- question: "What were the model's precision and recall?"
- context: "On the validation set, the classifier reached a precision of 0.87. We plan to report further metrics in future work."

**Output:**
```json
{"status": "partial", "answer": "Precision was 0.87; recall is not given.", "evidence": "the classifier reached a precision of 0.87"}
```

### Example 3 (insufficient, abstains)
**Input:**
- question: "What was the model's F1 score?"
- context: "The model achieved an accuracy of 91% on the test dataset."

**Output:**
```json
{"status": "insufficient", "answer": null, "evidence": null}
```

### Example 4 (false premise, abstains)
**Input:**
- question: "Why did the model reach 99% accuracy?"
- context: "The model achieved an accuracy of 91% on the test dataset."

**Output:**
```json
{"status": "insufficient", "answer": null, "evidence": null}
```

### Example 5 (error)
**Input:**
- question: ""
- context: "The model achieved an accuracy of 91% on the test dataset."

**Output:**
```json
{"status": "error", "answer": null, "evidence": null, "message": "question is missing or empty"}
```

## Error Handling
| Problem | What the function does |
|---------|------------------------|
| Question missing or empty | Returns `error` without calling the LLM |
| Context is not a string | Returns `error` without calling the LLM |
| Question or context too long | Returns `error` (asks to split the context into chunks) |
| Context is empty | Returns `insufficient` without calling the LLM (nothing retrieved = nothing to answer from) |
| API key not set | Returns `error` |
| API error (network, bad key, rate limit) | Retries once (waits 5 seconds on rate limits), then returns `error` |
| LLM returns invalid JSON | Retries once, then returns `error` |
| Wrong keys or invalid status | Retries once, then returns `error` |
| `insufficient` but answer/evidence filled in | Retries once, then returns `error` |
| Evidence is empty, or not found in the context | Retries once, then returns `error` (grounding check) |
| Status is the wrong type (for example a list) | Retries once, then returns `error` |
| Groq client can't be created | Returns `error` |

In all of these cases the function returns the same JSON shape instead of crashing.

**Grounding check:** I lowercase the evidence and the context, fix extra spaces and curly quotes, and remove quote marks around the evidence. Then I check if the evidence appears in the context. This catches made-up quotes, but it doesn't prove that the quote actually supports the answer.

## Testing
I tested the function with 30 test cases that I labeled myself: sufficient (8), partial (6), insufficient (5), irrelevant context (3), conflicting context (3), misleading questions (3) and empty input (2). I ran each case 3 times (90 function executions) to check both accuracy and whether the status stayed the same across runs. The test cases are in `test_cases.json`, and `evaluation.ipynb` runs them and saves every result to `results.csv`.

For a quick check, run it from the terminal:
```
python main.py --question "What was the model's F1 score?" --context "The model achieved an accuracy of 91% on the test dataset."
```
This should return `insufficient`, because the context doesn't mention F1.
