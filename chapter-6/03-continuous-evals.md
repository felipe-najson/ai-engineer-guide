# Continuous Evals: Regression Tests in CI Using the Golden Set

A one-time evaluation tells you how good your system is today. Continuous evaluation tells you whether a change made it better or worse — and blocks deployment if it didn't. This is the LLM equivalent of a test suite in a CI/CD pipeline.

---

## The Core Problem: Silent Regressions

In traditional software, a bug usually produces an error. In LLM systems, a change to the system prompt, chunking strategy, or model version can silently degrade answer quality — no exceptions, no 500 errors, just worse answers that users notice before you do.

Continuous evals catch this automatically:

```
Code change (prompt tweak, model upgrade, chunking change)
        │
        ▼
CI pipeline runs eval suite against golden set
        │
        ├── All metrics above thresholds → ✓ merge allowed
        └── Any metric below threshold   → ✗ merge blocked
```

---

## What to Test in CI

Run three levels of checks on every PR or merge to main:

### Level 1: Deterministic checks (fast, free)

These run in milliseconds and catch hard structural failures:

```python
def deterministic_checks(response: dict, entry: GoldenEntry) -> list[str]:
    failures = []

    # Format
    try:
        RAGResponse(**response)
    except Exception as e:
        failures.append(f"format: {e}")

    # Abstention correctness
    if not entry.is_answerable and not response.get("abstained"):
        failures.append("expected abstention, got answer")
    if entry.is_answerable and response.get("abstained"):
        failures.append("unexpected abstention")

    # Citation integrity
    source_ids = response.get("source_ids", [])
    retrieved_ids = set(response.get("_retrieved_ids", []))
    hallucinated = [sid for sid in source_ids if sid not in retrieved_ids]
    if hallucinated:
        failures.append(f"hallucinated citations: {hallucinated}")

    return failures
```

### Level 2: Retrieval metrics (fast, free)

Use the ground-truth chunk IDs from the golden set:

```python
def retrieval_check(response: dict, entry: GoldenEntry) -> dict:
    if not entry.is_answerable or not entry.relevant_chunk_ids:
        return {"skipped": True}

    retrieved = set(response.get("_retrieved_ids", []))
    relevant = set(entry.relevant_chunk_ids)
    hit = bool(retrieved & relevant)

    return {
        "recall_hit": hit,
        "reciprocal_rank": next(
            (1.0 / (i + 1) for i, cid in enumerate(response.get("_retrieved_ids", [])) if cid in relevant),
            0.0,
        ),
    }
```

### Level 3: LLM-as-judge (slower, costs tokens — run on subset)

Run on a 20–30 entry sample from the golden set for cost efficiency:

```python
def llm_judge_check(response: dict, entry: GoldenEntry) -> dict:
    if not entry.is_answerable or not entry.expected_answer:
        return {"skipped": True}
    if response.get("abstained"):
        return {"score": 0.0, "verdict": "incorrect", "reason": "abstained"}

    result = judge_correctness(
        question=entry.question,
        generated_answer=response.get("answer", ""),
        reference_answer=entry.expected_answer,
    )
    return {"score": result.score, "verdict": result.verdict, "reason": result.reason}
```

---

## The CI Eval Script

```python
# evals/ci_eval.py
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden-set", default="evals/golden_set_current.jsonl")
    parser.add_argument("--run-llm-judge", action="store_true")
    parser.add_argument("--judge-sample-size", type=int, default=20)
    parser.add_argument("--output", default="evals/ci_result.json")
    args = parser.parse_args()

    golden = load_golden_set(Path(args.golden_set))
    pipeline = load_pipeline()

    results = []
    det_failures = 0
    recall_hits = 0
    recall_total = 0
    judge_scores = []

    for entry in golden:
        response = pipeline(entry.question)

        # Level 1
        failures = deterministic_checks(response, entry)
        if failures:
            det_failures += 1

        # Level 2
        ret = retrieval_check(response, entry)
        if not ret.get("skipped"):
            recall_total += 1
            if ret["recall_hit"]:
                recall_hits += 1

        results.append({
            "entry_id": entry.id,
            "passed": len(failures) == 0,
            "failures": failures,
            "retrieval": ret,
        })

    # Level 3 (LLM judge on sample)
    if args.run_llm_judge:
        answerable = [e for e in golden if e.is_answerable and e.expected_answer]
        sample = answerable[:args.judge_sample_size]
        for entry in sample:
            response = pipeline(entry.question)
            judge = llm_judge_check(response, entry)
            if not judge.get("skipped"):
                judge_scores.append(judge["score"])

    # Aggregate
    n = len(golden)
    report = {
        "timestamp": datetime.utcnow().isoformat(),
        "n_entries": n,
        "deterministic_pass_rate": (n - det_failures) / n,
        "recall_at_5": recall_hits / recall_total if recall_total else None,
        "avg_correctness": sum(judge_scores) / len(judge_scores) if judge_scores else None,
        "results": results,
    }

    Path(args.output).write_text(json.dumps(report, indent=2))

    # Print summary
    print(f"\n{'='*50}")
    print(f"CI Eval Results")
    print(f"  Deterministic pass rate: {report['deterministic_pass_rate']:.1%}")
    if report['recall_at_5'] is not None:
        print(f"  Recall@5:                {report['recall_at_5']:.2f}")
    if report['avg_correctness'] is not None:
        print(f"  Avg correctness:         {report['avg_correctness']:.2f}")
    print(f"{'='*50}\n")

    # Exit code for CI gate
    thresholds = load_thresholds()
    failed = False

    if report["deterministic_pass_rate"] < thresholds["deterministic_pass_rate"]:
        print(f"FAIL: deterministic_pass_rate {report['deterministic_pass_rate']:.1%} < {thresholds['deterministic_pass_rate']:.1%}")
        failed = True

    if report["recall_at_5"] and report["recall_at_5"] < thresholds["recall_at_5"]:
        print(f"FAIL: recall@5 {report['recall_at_5']:.2f} < {thresholds['recall_at_5']:.2f}")
        failed = True

    if report["avg_correctness"] and report["avg_correctness"] < thresholds["avg_correctness"]:
        print(f"FAIL: avg_correctness {report['avg_correctness']:.2f} < {thresholds['avg_correctness']:.2f}")
        failed = True

    sys.exit(1 if failed else 0)

if __name__ == "__main__":
    main()
```

---

## Thresholds Configuration

```yaml
# evals/thresholds.yml
deterministic_pass_rate: 0.95
recall_at_5: 0.80
avg_correctness: 0.70
abstention_pass_rate: 0.95
citation_pass_rate: 0.98
```

Keep thresholds in version-controlled config. Raise them as the system improves — never lower them to make a PR pass.

---

## GitHub Actions CI Pipeline

```yaml
# .github/workflows/eval.yml
name: AI Pipeline Eval

on:
  pull_request:
    branches: [main]
  push:
    branches: [main]

jobs:
  eval:
    runs-on: ubuntu-latest
    timeout-minutes: 15

    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Install dependencies
        run: pip install -r requirements.txt

      - name: Start services
        run: docker compose up -d postgres
        
      - name: Wait for postgres
        run: sleep 5

      - name: Run deterministic + retrieval evals
        run: python evals/ci_eval.py --golden-set evals/golden_set_current.jsonl
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
          DATABASE_URL: ${{ secrets.DATABASE_URL }}

      - name: Run LLM-judge evals (on main branch only)
        if: github.ref == 'refs/heads/main'
        run: python evals/ci_eval.py --run-llm-judge --judge-sample-size 20
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
          DATABASE_URL: ${{ secrets.DATABASE_URL }}

      - name: Upload eval results
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: eval-results
          path: evals/ci_result.json
```

### Why LLM-judge runs only on main

LLM-judge checks cost real tokens (~$0.05–$0.20 per run). Running them on every PR is expensive. The compromise:
- **On PRs**: run deterministic checks + retrieval metrics (fast, free).
- **On merge to main**: run full suite including LLM-judge.

---

## Tracking Eval History Over Time

Store each CI run's results to detect gradual drift — a metric that slowly creeps below threshold is as dangerous as a sudden drop.

```python
# evals/track_history.py
import json
from pathlib import Path
from datetime import datetime

HISTORY_FILE = Path("evals/eval_history.jsonl")

def append_to_history(result: dict, git_sha: str, branch: str):
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "git_sha": git_sha[:8],
        "branch": branch,
        "deterministic_pass_rate": result["deterministic_pass_rate"],
        "recall_at_5": result.get("recall_at_5"),
        "avg_correctness": result.get("avg_correctness"),
    }
    with open(HISTORY_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")
```

Commit `eval_history.jsonl` to the repo. Over time it becomes a performance log that reveals regressions even before they hit alert thresholds.

---

## PR Comment with Eval Results

Post a summary comment on every PR so reviewers can see the eval impact immediately:

```yaml
      - name: Comment eval results on PR
        if: github.event_name == 'pull_request'
        uses: actions/github-script@v7
        with:
          script: |
            const fs = require('fs');
            const result = JSON.parse(fs.readFileSync('evals/ci_result.json'));
            const body = `## Eval Results
            | Metric | Score |
            |--------|-------|
            | Deterministic pass rate | ${(result.deterministic_pass_rate * 100).toFixed(1)}% |
            | Recall@5 | ${result.recall_at_5 ? result.recall_at_5.toFixed(2) : 'N/A'} |
            `;
            github.rest.issues.createComment({
              issue_number: context.issue.number,
              owner: context.repo.owner,
              repo: context.repo.repo,
              body
            });
```

---

## Further Reading

- [Chapter 3 — Automated evals: eval runner and golden set](../chapter-3/09-automated-evals.md)
- [Chapter 3 — Golden set: construction and versioning](../chapter-3/08-golden-set.md)
- [Langfuse — CI/CD integration](https://langfuse.com/docs/scores/external)
- [GitHub Actions — Environment secrets](https://docs.github.com/en/actions/security-guides/using-secrets-in-github-actions)
