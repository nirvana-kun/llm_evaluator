"""
LLM Evaluation Framework (Ollama)
-----------------------------------
Score and compare LLM outputs across multiple dimensions using a
local LLM as the judge. No API keys required.

Rubrics included: general, code quality, finance.
Supports: single eval, A/B comparison, batch eval with CSV export.

Requirements:
    pip install ollama
    ollama pull llama3.2

Usage:
    evaluator = LLMEvaluator(judge_model="llama3.2")
    score = evaluator.evaluate(
        prompt="Explain the Sharpe ratio",
        response="...",
        rubric=RUBRIC_FINANCE,
    )
    print(score.report())
"""

import csv
import json
import time
import statistics
from dataclasses import dataclass, field
from typing import Optional

try:
    import ollama
except ImportError:
    raise ImportError("Run: pip install ollama  — and make sure Ollama is running locally.")


# ── Rubrics ────────────────────────────────────────────────────────────────────

RUBRIC_GENERAL = {
    "accuracy":    "Is the information factually correct? (1=many errors, 5=fully accurate)",
    "relevance":   "Does the response directly address the prompt? (1=off-topic, 5=perfectly targeted)",
    "coherence":   "Is the response logically structured and easy to follow? (1=incoherent, 5=very clear)",
    "conciseness": "Is the response appropriately concise without missing key info? (1=verbose, 5=tight)",
    "helpfulness": "Would this response genuinely help the user? (1=unhelpful, 5=very helpful)",
}

RUBRIC_CODE = {
    "correctness":    "Does the code do what was asked? (1=broken, 5=fully correct)",
    "readability":    "Is the code clean and well-commented? (1=unreadable, 5=exemplary)",
    "efficiency":     "Is the code reasonably efficient? (1=very inefficient, 5=well-optimized)",
    "error_handling": "Does it handle edge cases and errors? (1=none, 5=comprehensive)",
    "best_practices": "Does it follow language/framework best practices? (1=ignores them, 5=follows all)",
}

RUBRIC_FINANCE = {
    "accuracy":       "Are the financial facts and figures correct? (1=many errors, 5=fully accurate)",
    "risk_awareness": "Does it mention relevant risks and caveats? (1=ignores risk, 5=thorough)",
    "actionability":  "Is the advice actionable and specific? (1=vague, 5=very actionable)",
    "compliance":     "Does it avoid giving unqualified financial advice? (1=reckless, 5=appropriately caveated)",
    "clarity":        "Is financial terminology explained clearly? (1=jargon-heavy, 5=very clear)",
}


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class EvalScore:
    prompt: str
    response: str
    rubric_name: str
    scores: dict[str, int]
    explanations: dict[str, str]
    overall: float = 0.0
    judge_model: str = "llama3.2"

    def __post_init__(self):
        if self.scores:
            self.overall = statistics.mean(self.scores.values())

    def report(self) -> str:
        lines = [f"=== Eval Report ({self.rubric_name}) | Judge: {self.judge_model} ==="]
        lines.append(f"Overall: {self.overall:.2f}/5.0\n")
        for criterion, score in self.scores.items():
            bar = "█" * score + "░" * (5 - score)
            lines.append(f"  {criterion:<18} [{bar}] {score}/5")
            lines.append(f"    → {self.explanations.get(criterion, '')}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "overall": self.overall,
            "rubric": self.rubric_name,
            "judge_model": self.judge_model,
            **{f"score_{k}": v for k, v in self.scores.items()},
            "prompt_snippet": self.prompt[:100],
            "response_snippet": self.response[:200],
        }


@dataclass
class ComparisonResult:
    prompt: str
    model_a: str
    model_b: str
    score_a: EvalScore
    score_b: EvalScore
    winner: str = ""

    def __post_init__(self):
        if self.score_a.overall > self.score_b.overall:
            self.winner = self.model_a
        elif self.score_b.overall > self.score_a.overall:
            self.winner = self.model_b
        else:
            self.winner = "tie"

    def report(self) -> str:
        return (
            f"=== A/B Comparison ===\n"
            f"Winner: {self.winner}\n"
            f"  {self.model_a}: {self.score_a.overall:.2f}/5\n"
            f"  {self.model_b}: {self.score_b.overall:.2f}/5"
        )


# ── Evaluator ──────────────────────────────────────────────────────────────────

class LLMEvaluator:
    def __init__(self, judge_model: str = "llama3.2"):
        self.judge_model = judge_model

    def evaluate(
        self,
        prompt: str,
        response: str,
        rubric: dict[str, str],
        rubric_name: str = "custom",
    ) -> EvalScore:
        criteria_block = "\n".join(f'- "{k}": {v}' for k, v in rubric.items())

        judge_prompt = f"""You are an expert LLM evaluator. Score the following response on each criterion from 1 to 5.

PROMPT GIVEN TO MODEL:
{prompt}

MODEL RESPONSE:
{response}

SCORING CRITERIA:
{criteria_block}

Return ONLY a JSON object. No markdown, no preamble, no explanation outside JSON.
Format exactly:
{{
  "scores": {{"criterion_name": score_integer, ...}},
  "explanations": {{"criterion_name": "one sentence reason", ...}}
}}
"""
        result = ollama.chat(
            model=self.judge_model,
            messages=[{"role": "user", "content": judge_prompt}],
        )
        text = result["message"]["content"].strip()

        # Strip markdown fences if the model wrapped the JSON
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

        parsed = json.loads(text)
        return EvalScore(
            prompt=prompt,
            response=response,
            rubric_name=rubric_name,
            scores=parsed["scores"],
            explanations=parsed["explanations"],
            judge_model=self.judge_model,
        )

    def compare(
        self,
        prompt: str,
        response_a: str,
        response_b: str,
        model_a: str = "Model A",
        model_b: str = "Model B",
        rubric: dict = RUBRIC_GENERAL,
        rubric_name: str = "general",
    ) -> ComparisonResult:
        print(f"Evaluating {model_a}...")
        score_a = self.evaluate(prompt, response_a, rubric, rubric_name)
        time.sleep(0.3)
        print(f"Evaluating {model_b}...")
        score_b = self.evaluate(prompt, response_b, rubric, rubric_name)
        return ComparisonResult(prompt, model_a, model_b, score_a, score_b)

    def batch_evaluate(
        self,
        cases: list[dict],
        rubric: dict = RUBRIC_GENERAL,
        rubric_name: str = "general",
        output_csv: Optional[str] = None,
    ) -> list[EvalScore]:
        results = []
        for i, case in enumerate(cases, 1):
            print(f"[{i}/{len(cases)}] Evaluating...")
            score = self.evaluate(case["prompt"], case["response"], rubric, rubric_name)
            results.append(score)
            time.sleep(0.2)

        if output_csv and results:
            with open(output_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=results[0].to_dict().keys())
                writer.writeheader()
                writer.writerows(r.to_dict() for r in results)
            print(f"Results saved to {output_csv}")

        avg = statistics.mean(r.overall for r in results)
        print(f"\nBatch complete. Average score: {avg:.2f}/5")
        return results


# ── CLI demo ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    evaluator = LLMEvaluator(judge_model="llama3.2")

    prompt = "What is the Sharpe ratio and how is it used in portfolio management?"
    response = """
    The Sharpe ratio measures risk-adjusted return. It's calculated as:
    Sharpe = (Portfolio Return - Risk-Free Rate) / Portfolio Standard Deviation
    A ratio above 1.0 is considered good; above 2.0 is excellent.
    Portfolio managers use it to compare strategies that have different risk profiles —
    a strategy returning 20% with high volatility may be worse than one returning 12%
    with low volatility if the Sharpe ratio is lower.
    """

    score = evaluator.evaluate(prompt, response, RUBRIC_FINANCE, rubric_name="finance")
    print(score.report())
