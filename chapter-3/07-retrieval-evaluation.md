# Retrieval Evaluation: Recall@k, MRR, Coverage, and Answerability

You cannot improve what you cannot measure. Retrieval evaluation provides quantitative metrics that tell you whether your retriever is actually surfacing the right chunks — independently of whether the LLM produces a good final answer.

---

## Why Evaluate Retrieval Separately from Generation

If the final answer is wrong, the fault could be in:
1. **Retrieval**: the correct chunk was never fetched.
2. **Generation**: the correct chunk was fetched but the LLM ignored or misread it.

Measuring retrieval in isolation isolates cause 1, allowing you to fix the retriever without changing the LLM — and vice versa.

---

## Ground Truth: The Retrieval Evaluation Dataset

Each entry in your evaluation dataset needs:

```python
from dataclasses import dataclass

@dataclass
class RetrievalEvalEntry:
    question: str
    relevant_chunk_ids: list[str]  # IDs of chunks that contain the correct answer
    is_answerable: bool            # False if the answer is not in the corpus at all
```

The `relevant_chunk_ids` are the **ground truth** — you must annotate these manually or semi-automatically (see `08-golden-set.md`).

---

## Metric 1: Recall@k

**Recall@k** measures: *Of all relevant chunks, how many did the retriever find within its top-k results?*

```
Recall@k = |relevant ∩ retrieved_top_k| / |relevant|
```

A Recall@5 of 0.85 means: for 85% of questions, at least one relevant chunk appeared in the top 5 results.

```python
def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> float:
    if not relevant_ids:
        return 1.0  # nothing to retrieve — trivially satisfied

    top_k = set(retrieved_ids[:k])
    relevant = set(relevant_ids)
    return len(top_k & relevant) / len(relevant)


def evaluate_recall(
    dataset: list[RetrievalEvalEntry],
    retrieve_fn,
    k: int = 5,
) -> dict:
    scores = []
    for entry in dataset:
        if not entry.is_answerable:
            continue  # skip unanswerable — retrieval is expected to return nothing

        retrieved = retrieve_fn(entry.question)
        retrieved_ids = [c.id for c in retrieved]
        score = recall_at_k(retrieved_ids, entry.relevant_chunk_ids, k)
        scores.append(score)

    return {
        f"recall@{k}": sum(scores) / len(scores) if scores else 0.0,
        "n_evaluated": len(scores),
    }
```

### Interpreting Recall@k

| Score | Quality |
|-------|---------|
| ≥ 0.9 | Excellent retrieval |
| 0.7–0.9 | Good — investigate failures |
| 0.5–0.7 | Needs improvement (chunking, embeddings, or threshold) |
| < 0.5 | Poor — likely a fundamental pipeline issue |

---

## Metric 2: MRR (Mean Reciprocal Rank)

**MRR** measures *how highly ranked* the first relevant result is. A relevant chunk at rank 1 scores 1.0; at rank 3 it scores 0.33; at rank 10 it scores 0.1.

```
MRR = (1 / |Q|) * Σ  1 / rank_of_first_relevant_result
```

```python
def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0  # no relevant result found


def mean_reciprocal_rank(
    dataset: list[RetrievalEvalEntry],
    retrieve_fn,
) -> dict:
    scores = []
    for entry in dataset:
        if not entry.is_answerable:
            continue

        retrieved = retrieve_fn(entry.question)
        retrieved_ids = [c.id for c in retrieved]
        rr = reciprocal_rank(retrieved_ids, set(entry.relevant_chunk_ids))
        scores.append(rr)

    return {
        "mrr": sum(scores) / len(scores) if scores else 0.0,
        "n_evaluated": len(scores),
    }
```

### Recall@k vs MRR

| Metric | What it measures | Best for |
|--------|-----------------|----------|
| Recall@k | Did the answer exist somewhere in top-k? | RAG (LLM reads all k chunks) |
| MRR | How soon did the first relevant chunk appear? | Search / ranking systems where position matters |

For RAG pipelines, **Recall@k is usually more important** — the LLM can read all k chunks. MRR matters more if you are surfacing a single "best match" to the user.

---

## Metric 3: Coverage

**Coverage** measures the proportion of questions in your dataset for which at least one relevant chunk was retrieved (regardless of rank). It is Recall@k measured as a binary hit/miss.

```python
def coverage(
    dataset: list[RetrievalEvalEntry],
    retrieve_fn,
    k: int = 5,
    threshold: float = 0.65,
) -> dict:
    hits = 0
    misses = []

    for entry in dataset:
        if not entry.is_answerable:
            continue

        retrieved = retrieve_fn(entry.question)
        retrieved_ids = {c.id for c in retrieved[:k]}
        relevant_ids = set(entry.relevant_chunk_ids)

        if retrieved_ids & relevant_ids:
            hits += 1
        else:
            misses.append(entry.question)

    total = sum(1 for e in dataset if e.is_answerable)
    return {
        "coverage": hits / total if total else 0.0,
        "missed_questions": misses,
        "n_total": total,
    }
```

**Coverage is the most user-visible metric**: if coverage is 80%, 20% of questions will receive a hallucinated or abstained answer due to retrieval failure — regardless of how good the LLM is.

---

## Metric 4: Answerability

**Answerability** measures whether the corpus can even answer a given question. It distinguishes between:
- Questions your retriever fails to answer (a retrieval problem you can fix).
- Questions your corpus cannot answer (an indexing/coverage problem).

```python
class AnswerabilityResult(BaseModel):
    is_answerable: bool
    reason: str

ANSWERABILITY_PROMPT = """
Given a question and a set of retrieved document chunks, determine whether
the chunks contain enough information to correctly answer the question.

is_answerable: true if the question CAN be answered from the provided chunks.
is_answerable: false if the information is missing, incomplete, or unrelated.
"""

def check_answerability(
    question: str,
    chunks: list[DocumentChunk],
) -> AnswerabilityResult:
    context = "\n\n".join(f"[{c.doc_id}]: {c.content}" for c in chunks)

    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[
            {"role": "system", "content": ANSWERABILITY_PROMPT},
            {"role": "user",   "content": f"<context>\n{context}\n</context>\n\nQuestion: {question}"},
        ],
        response_format=AnswerabilityResult,
    )
    return response.choices[0].message.parsed
```

### Using answerability to distinguish failure modes

```python
def diagnose_retrieval_failure(entry: RetrievalEvalEntry, retrieved: list[DocumentChunk]):
    hit = any(c.id in entry.relevant_chunk_ids for c in retrieved)
    answerable = check_answerability(entry.question, retrieved).is_answerable

    if hit and answerable:
        return "pass"
    elif not hit and not answerable:
        return "corpus_gap"     # document doesn't exist in the index
    elif not hit and answerable:
        return "retrieval_miss" # document exists but wasn't retrieved
    else:
        return "reranking_issue"  # retrieved but ranked too low
```

---

## Full Evaluation Run

```python
def run_retrieval_evaluation(
    dataset: list[RetrievalEvalEntry],
    retrieve_fn,
    k: int = 5,
) -> dict:

    recall_result = evaluate_recall(dataset, retrieve_fn, k=k)
    mrr_result = mean_reciprocal_rank(dataset, retrieve_fn)
    coverage_result = coverage(dataset, retrieve_fn, k=k)

    return {
        **recall_result,
        **mrr_result,
        **coverage_result,
        "k": k,
    }

# Example output:
# {
#   "recall@5": 0.84,
#   "mrr": 0.71,
#   "coverage": 0.88,
#   "missed_questions": ["What is the SLA for premium support?", ...],
#   "n_evaluated": 50,
# }
```

---

## Benchmark Targets and Iteration Loop

| Metric | Minimum acceptable | Target |
|--------|--------------------|--------|
| Recall@5 | 0.75 | 0.90 |
| MRR | 0.60 | 0.80 |
| Coverage | 0.80 | 0.95 |

**Iteration loop:**

```
Run evaluation → identify missed questions
       │
       ▼
Diagnose failure mode
  ├── corpus_gap     → add missing documents / improve chunking coverage
  ├── retrieval_miss → improve embeddings, lower threshold, add hybrid retrieval
  └── reranking_issue → add reranker (Chapter 3 doc 01)
       │
       ▼
Make change → re-run evaluation → compare metrics
```

---

## Further Reading

- [RAGAS — Retrieval evaluation](https://docs.ragas.io/en/latest/concepts/metrics/context_recall.html)
- [Pinecone — RAG evaluation metrics](https://www.pinecone.io/learn/series/rag/rag-evaluation/)
- [AI Engineer Roadmap — Model Evaluation](https://roadmap.sh/ai-engineer)
