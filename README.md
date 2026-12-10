# RAG Answerability Checker

ARIN 5530 – Core Task Project: Stable Working Function Using LLM
Anushka Naidu Maddisetty

## What I built

For this project, I built a Python function that checks whether the retrieved context has enough information to answer a question. If there is not enough information, the function abstains instead of generating an unsupported answer.

I chose this project because it connects to my research on RAG abstention. While reading papers for my research proposal, I noticed that RAG systems can sometimes generate answers even when the retrieved context does not support them. I wanted to build a simple function that could help address this problem.

## How it works

The function takes a question and context as inputs. It first checks the inputs, sends them to the LLM through Groq, and validates the response before returning the output.

The function returns one of four statuses:

- **Sufficient:** The context has enough information to fully answer the question.
- **Partial:** The context has enough information to answer only part of the question.
- **Insufficient:** The context does not have enough information, so the function abstains.
- **Error:** There is an issue with the input, API or output.

For sufficient and partial responses, the function also returns an answer and evidence from the context.

## Project files

- `skill.md` – Function purpose, input and output specifications, prompts, examples and error handling.
- `main.py` – Python implementation of the function.
- `test_cases.json` – 30 labeled test cases.
- `evaluation.ipynb` – Notebook used to test and evaluate the function.
- `results.csv` – Results from all 90 function executions.
- `requirements.txt` – Required Python packages.
- `README.md` – Project documentation.
- `Reflection.pdf` – My reflection on the project.

## Setup

Install Python 3.9 or above and run the following command to install the required packages:

```
pip install -r requirements.txt
```

Create a Groq API key at console.groq.com and set it as an environment variable.

For Mac or Linux:

```
export GROQ_API_KEY="your-key-here"
```

For Windows PowerShell:

```
$env:GROQ_API_KEY="your-key-here"
```

I used `openai/gpt-oss-120b` for this project. The model can also be changed using `GROQ_MODEL`.

## How to use it

Import the function from `main.py` and provide a question and context.

```python
from main import check_answerability

result = check_answerability(
    question="What was the model's accuracy on the test set?",
    context="The model achieved an accuracy of 91% on the test dataset."
)

print(result)
```

The function should return:

```json
{
    "status": "sufficient",
    "answer": "91%",
    "evidence": "The model achieved an accuracy of 91% on the test dataset."
}
```

If I ask about the F1 score using the same context, the function should return `insufficient` because that information is not provided.

The function can also be used from the command line:

```
python main.py --question "..." --context "..."
```

## How to test it

Open `evaluation.ipynb` in Jupyter Notebook and run all the cells. If the Groq API key is not set, the notebook will ask for it.

I created 30 test cases covering different situations:

- Sufficient context (8)
- Partial context (6)
- Insufficient context (5)
- Irrelevant context (3)
- Conflicting context (3)
- Misleading questions (3)
- Empty inputs (2)

I ran each test case three times, resulting in 90 function executions. I wanted to check not only whether the function returned the correct status but also whether it was consistent across multiple runs.

The notebook calculates the evaluation metrics, shows a confusion matrix and any incorrect predictions, and saves the results in `results.csv`. I also added a short pause between executions to handle Groq's rate limit. Additional test cases can be added to `test_cases.json`.

## Results

I evaluated the final version of my function on December 2, 2026.

| Metric | Result |
|---|---|
| Status accuracy | 100% |
| No unexpected errors | 100% |
| Correct abstention rate | 100% |
| Incorrect abstention rate | 0% |
| Answer keyword match | 100% |
| Status consistency | 100% |
| Average execution time | 0.65 seconds |

The function returned the expected status in all 90 executions. It also returned the same status across all three runs for each test case.

Although the results were good, there are a few limitations. Status consistency only checks whether the status remains the same, and keyword matching does not necessarily mean that the entire answer is correct.

One interesting thing I noticed was that test case 11 returned insufficient in my earlier evaluation but returned partial in my final evaluation. The question asked for the exact population of a city, but the context only provided a range. This made me realize that even with the same prompt and model settings, the results may not always be consistent across different sessions.

## Design choices

My main goal was to make the function work reliably rather than adding multiple features.

I used a temperature of 0 and a fixed seed to improve consistency. I also used JSON mode to get structured outputs and added my own validation checks instead of completely depending on the LLM.

For grounding, I check whether the evidence returned by the model exists in the original context. I normalize capitalization, spaces and quotation marks before comparing them. However, just because the evidence exists in the context does not necessarily mean that it supports the answer.

If the LLM returns an invalid response, the function retries once before returning an error message. I also added error handling for invalid inputs, API errors and incorrect output formats.

If the context is empty, the function directly returns insufficient without making an LLM call.
