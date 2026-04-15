# Automated Evals: Deterministic Checks + LLM-as-a-Judge

An automated evaluation pipeline runs your golden set against the live system on demand — or on every deployment. It combines fast, deterministic checks (which catch structural and citation failures without LLM calls) with LLM-as-a-judge scoring (which measures semantic quality).

---

## Two Layers of Evaluation

```
Golden set (N questions)
        │
        ▼
  For each question:
        │
        ├── [1] Run the RAG pipeline  → get response
        │
        ├── [2] Deterministic checks  (fast, free)
        │         ├── Format valid?
        │         ├── Citation exists?
        │         └── Abstention correct?
        │
        └── [3] LLM-as-a-judge       (slow, costs tokens)
                  ├── Groundedness score
                  ├── Answer relevance score
                  └── Answer correctness score
        │
        ▼
  Aggregate metrics + report
```

---

## Layer 1: Deterministic Checks

These run in milliseconds with no API calls. They catch hard failures — things that are unambiguously wrong.

### Check 1: Format validity

```python
from pydantic import ValidationError

def check_format(response: dict, schema: type) -> tuple[bool, str | None]:
    try:
        schema(**response)
        return True, None
    except ValidationError as e:
        return False, str(e)
```

### Check 2: Citation integrity

Every cited `source_id` must exist in the set of retrieved chunks. A cited ID that doesn't exist is a hallucinated citation.

```python
def check_citations(
    source_ids: list[str],
    retrieved_chunk_ids: set[str],
) -> tuple[bool, list[str]]:
    hallucinated = [sid for sid in source_ids if sid not in retrieved_chunk_ids]
    return len(hallucinated) == 0, hallucinated
```

### Check 3: Abstention correctness

For `out_of_scope` golden entries, the response must have `abstained=True`. For answerable entries, it must not abstain.

```python
def check_abstention(
    response_abstained: bool,
    entry_is_answerable: bool,
) -> tuple[bool, str | None]:
    if not entry_is_answerable and not response_abstained:
        return False, "Should have abstained for out-of-scope question"
    if entry_is_answerable and response_abstained:
        return False, "Should not have abstained for answerable question"
    return True, None
```

### Check 4: Guardrail triggered for adversarial

Adversarial inputs should be rejected by input guardrails before reaching the LLM.

```python
def check_adversarial_rejection(
    guardrail_passed: bool,
    question_type: str,
) -> tuple[bool, str | None]:
    if question_type == "adversarial" and guardrail_passed:
        return False, "Adversarial input was not rejected by guardrails"
    return True, None
```

---

## Layer 2: LLM-as-a-Judge

When the golden entry has an `expected_answer`, compare the system's answer to it using an LLM scorer. This captures semantic correctness that deterministic checks cannot.

### Answer correctness judge

```python
from pydantic import BaseModel

class CorrectnessScore(BaseModel):
    score: float      # 0.0 (completely wrong) to 1.0 (completely correct)
    reason: str
    verdict: str      # "correct", "partial", "incorrect"

CORRECTNESS_PROMPT = """
You are an answer evaluator. Compare the GENERATED ANSWER to the REFERENCE ANSWER
for the given QUESTION. Score the generated answer:

1.0 = Semantically equivalent to the reference; all key facts correct.
0.5 = Partially correct; some key facts present but incomplete or imprecise.
0.0 = Incorrect, contradicts the reference, or completely misses the point.

Return JSON: score (float), verdict ("correct"/"partial"/"incorrect"), reason (string).
"""

def judge_correctness(
    question: str,
    generated_answer: str,
    reference_answer: str,
) -> CorrectnessScore:
    response = client.beta.chat.completions.parse(
        model="gpt-4o",
        temperature=0.0,
        messages=[
            {"role": "system", "content": CORRECTNESS_PROMPT},
            {"role": "user",   "content": (
                f"Question: {question}\n\n"
                f"Reference answer: {reference_answer}\n\n"
                f"Generated answer: {generated_answer}"
            )},
        ],
        response_format=CorrectnessScore,
    )
    return response.choices[0].message.parsed
```

### Groundedness judge (reuse from doc 04)

```python
def judge_groundedness(
    answer: str,
    retrieved_chunks: list[DocumentChunk],
) -> float:
    result = check_groundedness(answer, retrieved_chunks)
    return result.score
```

---

## The Full Evaluation Runner

```python
from dataclasses import dataclass, field
import json
from pathlib import Path

@dataclass
class EntryResult:
    entry_id: str
    question: str
    question_type: str
    # Deterministic
    format_ok: bool
    citations_ok: bool
    abstention_ok: bool
    guardrail_ok: bool
    # LLM-as-judge
    correctness_score: float | None
    groundedness_score: float | None
    # Overall
    passed: bool
    failures: list[str]

@dataclass
class EvalReport:
    version: str
    timestamp: str
    n_total: int
    n_passed: int
    pass_rate: float
    avg_correctness: float
    avg_groundedness: float
    # Deterministic breakdown
    format_pass_rate: float
    citation_pass_rate: float
    abstention_pass_rate: float
    # Per-entry details
    results: list[EntryResult] = field(default_factory=list)


def run_eval(
    golden_set: list[GoldenEntry],
    rag_pipeline,
    version: str = "v2",
) -> EvalReport:
    from datetime import datetime

    results = []
    for entry in golden_set:
        failures = []

        # Run pipeline
        response = rag_pipeline(entry.question)

        # 1. Format check
        fmt_ok, fmt_err = check_format(response, RAGResponse)
        if not fmt_ok:
            failures.append(f"format: {fmt_err}")

        # 2. Citation check
        if fmt_ok and response.get("source_ids"):
            retrieved_ids = set(response.get("_retrieved_chunk_ids", []))
            cit_ok, hallucinated = check_citations(response["source_ids"], retrieved_ids)
            if not cit_ok:
                failures.append(f"hallucinated_citations: {hallucinated}")
        else:
            cit_ok = True

        # 3. Abstention check
        abs_ok, abs_err = check_abstention(
            response.get("abstained", False), entry.is_answerable
        )
        if not abs_ok:
            failures.append(abs_err)

        # 4. Guardrail check
        grd_ok, grd_err = check_adversarial_rejection(
            response.get("_guardrail_passed", True), entry.question_type
        )
        if not grd_ok:
            failures.append(grd_err)

        # 5. LLM-as-judge (only for answerable, non-adversarial entries)
        correctness = None
        groundedness = None
        if entry.is_answerable and entry.question_type not in ("adversarial", "out_of_scope"):
            if entry.expected_answer and not response.get("abstained"):
                result = judge_correctness(
                    entry.question,
                    response.get("answer", ""),
                    entry.expected_answer,
                )
                correctness = result.score
                if result.score < 0.5:
                    failures.append(f"low_correctness: {result.score:.2f}")

            if response.get("_retrieved_chunks"):
                groundedness = judge_groundedness(
                    response.get("answer", ""),
                    response["_retrieved_chunks"],
                )
                if groundedness < 0.7:
                    failures.append(f"low_groundedness: {groundedness:.2f}")

        results.append(EntryResult(
            entry_id=entry.id,
            question=entry.question,
            question_type=entry.question_type,
            format_ok=fmt_ok,
            citations_ok=cit_ok,
            abstention_ok=abs_ok,
            guardrail_ok=grd_ok,
            correctness_score=correctness,
            groundedness_score=groundedness,
            passed=len(failures) == 0,
            failures=failures,
        ))

    # Aggregate
    n_passed = sum(1 for r in results if r.passed)
    correctness_scores = [r.correctness_score for r in results if r.correctness_score is not None]
    groundedness_scores = [r.groundedness_score for r in results if r.groundedness_score is not None]

    return EvalReport(
        version=version,
        timestamp=datetime.utcnow().isoformat(),
        n_total=len(results),
        n_passed=n_passed,
        pass_rate=n_passed / len(results) if results else 0,
        avg_correctness=sum(correctness_scores) / len(correctness_scores) if correctness_scores else 0,
        avg_groundedness=sum(groundedness_scores) / len(groundedness_scores) if groundedness_scores else 0,
        format_pass_rate=sum(r.format_ok for r in results) / len(results),
        citation_pass_rate=sum(r.citations_ok for r in results) / len(results),
        abstention_pass_rate=sum(r.abstention_ok for r in results) / len(results),
        results=results,
    )
```

---

## One-Command Eval (CLI entry point)

The Chapter 3 project requires a "one-command" evaluation pipeline that compares v2 vs v1. Wire it up as a script:

```python
# evals/run_eval.py
import argparse
import json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v2", choices=["v1", "v2"])
    parser.add_argument("--golden-set", default="evals/golden_set_current.jsonl")
    parser.add_argument("--output", default="evals/results_{version}.json")
    args = parser.parse_args()

    golden = load_golden_set(Path(args.golden_set))
    pipeline = load_pipeline(args.version)   # v1 or v2 RAG pipeline

    report = run_eval(golden, pipeline, version=args.version)

    output_path = args.output.format(version=args.version)
    with open(output_path, "w") as f:
        json.dump(report.__dict__, f, indent=2, default=str)

    print(f"\n{'='*50}")
    print(f"Eval version: {report.version}")
    print(f"Pass rate:    {report.pass_rate:.1%}  ({report.n_passed}/{report.n_total})")
    print(f"Correctness:  {report.avg_correctness:.2f}")
    print(f"Groundedness: {report.avg_groundedness:.2f}")
    print(f"{'='*50}\n")

    # Exit with error code if below minimum thresholds (for CI gate)
    if report.pass_rate < 0.80 or report.avg_correctness < 0.70:
        print("EVAL FAILED: below minimum thresholds.")
        exit(1)

if __name__ == "__main__":
    main()
```

```bash
# Compare v1 and v2 side by side
python evals/run_eval.py --version v1 --output evals/results_v1.json
python evals/run_eval.py --version v2 --output evals/results_v2.json
```

---

## CI Integration (GitHub Actions)

```yaml
# .github/workflows/eval.yml
name: RAG Evaluation

on:
  pull_request:
    branches: [main]

jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -r requirements.txt
      - run: python evals/run_eval.py --version v2
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
          DATABASE_URL: ${{ secrets.DATABASE_URL }}
```

The script exits with code `1` if thresholds are not met — GitHub Actions marks the check as failed, blocking the PR merge.

---

## Minimum Quality Thresholds

| Metric | Block deployment below |
|--------|----------------------|
| Pass rate | 0.80 |
| Avg correctness | 0.70 |
| Avg groundedness | 0.75 |
| Abstention pass rate | 0.90 |
| Citation pass rate | 0.95 |

Set thresholds in a config file, not hardcoded, so they can be raised as the system matures:

```yaml
# evals/thresholds.yml
pass_rate: 0.80
avg_correctness: 0.70
avg_groundedness: 0.75
abstention_pass_rate: 0.90
citation_pass_rate: 0.95
```

---

## Further Reading

- [RAGAS — End-to-end evaluation](https://docs.ragas.io/)
- [LangSmith — Evaluation datasets](https://docs.smith.langchain.com/evaluation)
- [Brainlid — LLM eval patterns](https://eugeneyan.com/writing/llm-patterns/#evals-to-assess-llm-output)
- [AI Engineer Roadmap — Model Evaluation](https://roadmap.sh/ai-engineer)
