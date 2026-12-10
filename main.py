"""
RAG Answerability Checker - ARIN 5530 Core Task Project
Anushka Naidu Maddisetty

Checks if the retrieved context actually has enough info to answer a question.
If it doesn't, the function abstains (answer = None) instead of guessing.

Example:
    from main import check_answerability
    check_answerability("What was the accuracy?", "The model reached 91% accuracy.")

Or from the terminal:
    python main.py --question "What was the accuracy?" --context "The model reached 91% accuracy."
"""

import argparse
import json
import os
import re
import time

from groq import Groq

# settings
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TEMPERATURE = 0
MAX_QUESTION_CHARS = 1_000
MAX_CONTEXT_CHARS = 20_000
VALID_STATUSES = {"sufficient", "partial", "insufficient"}

# prompts
SYSTEM_PROMPT = """You are an answerability checker for a RAG (retrieval-augmented generation) system.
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
{"status": "sufficient" | "partial" | "insufficient", "answer": string or null, "evidence": string or null}"""

USER_PROMPT_TEMPLATE = """QUESTION:
{question}

CONTEXT:
{context}

Return only the JSON object."""


# helper functions
def _error(message):
    """Same output shape for every error, so nothing downstream breaks."""
    return {"status": "error", "answer": None, "evidence": None, "message": message}


def _normalize(text):
    """Lowercase, fix curly quotes and extra spaces before comparing quotes.
    I added this so tiny formatting differences don't get flagged as made-up evidence."""
    text = text.lower()
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def _validate_output(data, context):
    """Returns None if the output looks good, otherwise a short reason why not."""
    if not isinstance(data, dict):
        return "output is not a JSON object"
    if set(data.keys()) != {"status", "answer", "evidence"}:
        return f"wrong keys: {sorted(data.keys())}"

    status, answer, evidence = data["status"], data["answer"], data["evidence"]

    # check the type first - a list or dict here would crash the set lookup
    if not isinstance(status, str) or status not in VALID_STATUSES:
        return f"invalid status: {status!r}"

    if status == "insufficient":
        if answer is not None or evidence is not None:
            return "insufficient must have answer and evidence set to null"
        return None

    # sufficient or partial need an answer and evidence
    if not isinstance(answer, str) or not answer.strip():
        return f"{status} needs a non-empty answer"
    if not isinstance(evidence, str) or not evidence.strip():
        return f"{status} needs non-empty evidence"
    # grounding check: the (normalized) evidence has to be in the context.
    # this only shows the quote is real, not that it actually supports the answer
    quote = _normalize(evidence.strip(" \"'"))
    if not quote:
        return f"{status} needs non-empty evidence"
    if quote not in _normalize(context):
        return "evidence was not found in the context (normalized match)"
    return None


def _call_llm(client, question, context):
    """Sends one request to Groq and returns the raw reply text."""
    response = client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        seed=42,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(question=question, context=context)},
        ],
    )
    return response.choices[0].message.content


# main function
def check_answerability(question, context, client=None):
    """
    Checks whether `context` is enough to answer `question`.

    Returns {"status", "answer", "evidence"} where status is sufficient, partial
    or insufficient. If something goes wrong, status is "error" and there's
    also a "message" saying what happened.
    """
    # input checks first (no need to call the LLM for these)
    if not isinstance(question, str):
        return _error("question must be a string")
    if not question.strip():
        return _error("question is missing or empty")
    if context is None:
        context = ""
    if not isinstance(context, str):
        return _error("context must be a string")
    if len(question) > MAX_QUESTION_CHARS:
        return _error(f"question is longer than {MAX_QUESTION_CHARS} characters")
    if len(context) > MAX_CONTEXT_CHARS:
        return _error(f"context is longer than {MAX_CONTEXT_CHARS} characters; split it into smaller chunks")

    # nothing retrieved = nothing to answer from, so just abstain
    if not context.strip():
        return {"status": "insufficient", "answer": None, "evidence": None}

    # call the LLM, and retry once if the output isn't valid
    if client is None:
        if not os.getenv("GROQ_API_KEY"):
            return _error("GROQ_API_KEY is not set")
        try:
            client = Groq()
        except Exception as e:
            return _error(f"could not create Groq client: {type(e).__name__}: {e}")

    last_problem = None
    for attempt in range(2):
        try:
            raw = _call_llm(client, question.strip(), context.strip())
        except Exception as e:  # rate limits, network issues, bad key...
            last_problem = f"API error: {type(e).__name__}: {e}"
            if "rate" in str(e).lower() and attempt == 0:
                time.sleep(5)  # wait a bit before retrying on rate limits
            continue

        # make sure the output is valid JSON with the right fields
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            last_problem = "LLM did not return valid JSON"
            continue

        problem = _validate_output(data, context)
        if problem is None:
            return {"status": data["status"], "answer": data["answer"], "evidence": data["evidence"]}
        last_problem = problem

    return _error(f"failed after 2 attempts ({last_problem})")


# run from the terminal
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Answerability Checker")
    parser.add_argument("--question", required=True, help="The question to check")
    parser.add_argument("--context", default="", help="The retrieved context")
    args = parser.parse_args()
    print(json.dumps(check_answerability(args.question, args.context), indent=2))
