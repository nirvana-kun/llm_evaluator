# LLM Evaluation Framework

Score and compare LLM outputs using a local LLM as the judge. No API keys required. Useful for benchmarking models, validating prompt changes, and auditing response quality at scale.

## What it does

- Score any LLM response against a rubric (1-5 per criterion)
- Three built-in rubrics: general, code quality, finance
- A/B comparison between two responses — declares a winner
- Batch evaluation with CSV export
- Fully local via Ollama

## Setup

**1. Install Ollama** — [ollama.com](https://ollama.com)

**2. Pull a model**

```bash
ollama pull llama3.2
```

**3. Install dependency**

```bash
pip install ollama
```

**4. Run the demo**

```bash
python evaluator.py
```

## Usage

### Single evaluation

```python
from evaluator import LLMEvaluator, RUBRIC_FINANCE

evaluator = LLMEvaluator(judge_model="llama3.2")

score = evaluator.evaluate(
    prompt="What is the Sharpe ratio?",
    response="The Sharpe ratio measures risk-adjusted return...",
    rubric=RUBRIC_FINANCE,
    rubric_name="finance",
)

print(score.report())
# Overall: 4.20/5.0
# accuracy           [████░] 4/5
# risk_awareness     [███░░] 3/5  ...
```

### A/B comparison

```python
result = evaluator.compare(
    prompt="Explain options pricing",
    response_a="...",
    response_b="...",
    model_a="llama3.2",
    model_b="mistral",
    rubric=RUBRIC_FINANCE,
)
print(result.report())
# Winner: llama3.2  (4.2 vs 3.8)
```

### Batch evaluation

```python
cases = [
    {"prompt": "Explain VaR", "response": "..."},
    {"prompt": "What is beta?", "response": "..."},
]

results = evaluator.batch_evaluate(cases, rubric=RUBRIC_FINANCE, output_csv="eval_results.csv")
```

## Built-in rubrics

| Rubric | Criteria |
|--------|----------|
| `RUBRIC_GENERAL` | accuracy, relevance, coherence, conciseness, helpfulness |
| `RUBRIC_CODE` | correctness, readability, efficiency, error_handling, best_practices |
| `RUBRIC_FINANCE` | accuracy, risk_awareness, actionability, compliance, clarity |

## Custom rubric

```python
MY_RUBRIC = {
    "depth": "Does it cover the topic in sufficient depth? (1=surface, 5=thorough)",
    "sourcing": "Are claims backed by reasoning? (1=unsupported, 5=well-reasoned)",
}

score = evaluator.evaluate(prompt, response, rubric=MY_RUBRIC, rubric_name="custom")
```

## Project structure

```
llm_eval/
├── evaluator.py      LLMEvaluator, EvalScore, ComparisonResult, rubrics
└── requirements.txt
```

## Connection to quant finance track

Use this to evaluate the quality of LLM-generated financial analysis, trade rationale summaries, or term sheet explanations — building confidence before relying on them in downstream pipelines.
