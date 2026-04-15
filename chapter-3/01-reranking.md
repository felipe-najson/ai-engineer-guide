# Reranking: Concepts, Motivation, and Pipeline Integration

Vector search retrieves candidates efficiently but imprecisely. Reranking is a second-pass scoring step that re-orders those candidates based on a richer understanding of relevance — dramatically improving the quality of what the LLM actually sees.

---

## Why Vector Search Alone Is Not Enough

Embedding-based retrieval compresses meaning into a fixed-size vector. This works well for capturing general topic similarity but struggles with:

- **Precise question answering**: a chunk about "payment methods" scores high for "how do I pay?" but may not contain the specific answer.
- **Asymmetric queries**: short questions vs. long document passages have inherently different embedding distributions.
- **Keyword specificity**: "What is the late fee for Plan B?" may retrieve chunks about Plan A because both are semantically close.

Reranking addresses this by applying a more powerful model to a small shortlist (e.g. top-20 retrieved chunks) and re-scoring each one specifically against the query.

---

## The Two-Stage Retrieval Pipeline

```
Query
  │
  ▼
[Stage 1: Vector search]
  └── Fast, approximate, broad
  └── Retrieve top-N candidates (e.g. N=20)
  │
  ▼
[Stage 2: Reranker]
  └── Slow, precise, expensive
  └── Re-score each candidate against the query
  └── Return top-k (e.g. k=5) by reranker score
  │
  ▼
[LLM generation]
```

Stage 1 is optimized for **recall** (don't miss the answer).
Stage 2 is optimized for **precision** (don't pass noise to the LLM).

---

## How Rerankers Work

A **cross-encoder reranker** takes the query and a candidate chunk as a joint input and outputs a single relevance score. Unlike embedding models (which encode query and document independently), cross-encoders compare them together — allowing deeper interaction.

```
Embedding model (bi-encoder):
  query  → vector_q
  chunk  → vector_c
  score  = cosine(vector_q, vector_c)   ← approximate, fast

Cross-encoder reranker:
  [query, chunk] → transformer → relevance score   ← precise, slow
```

Because cross-encoders process both texts together, they are **10–100x slower** than embedding search — which is why they're only applied to a small shortlist, not the full corpus.

---

## Common Reranker Models

| Model | Provider | Notes |
|-------|----------|-------|
| `rerank-english-v3.0` | Cohere | High quality, easy API |
| `rerank-multilingual-v3.0` | Cohere | Multilingual support |
| `ms-marco-MiniLM-L-6-v2` | HuggingFace | Open-source, fast |
| `bge-reranker-large` | HuggingFace (BAAI) | Strong open-source option |
| Jina Reranker | Jina AI | API + local versions |

---

## Implementation: Cohere Reranker

```python
import cohere
from dataclasses import dataclass

co = cohere.Client("YOUR_COHERE_API_KEY")

@dataclass
class RankedChunk:
    chunk: DocumentChunk
    rerank_score: float

def rerank(
    query: str,
    chunks: list[DocumentChunk],
    top_k: int = 5,
    model: str = "rerank-english-v3.0",
) -> list[RankedChunk]:
    if not chunks:
        return []

    response = co.rerank(
        model=model,
        query=query,
        documents=[chunk.content for chunk in chunks],
        top_n=top_k,
    )

    return [
        RankedChunk(
            chunk=chunks[result.index],
            rerank_score=result.relevance_score,
        )
        for result in response.results
    ]
```

---

## Implementation: Local Reranker (HuggingFace)

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank_local(
    query: str,
    chunks: list[DocumentChunk],
    top_k: int = 5,
) -> list[tuple[DocumentChunk, float]]:
    pairs = [(query, chunk.content) for chunk in chunks]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]
```

---

## Full Two-Stage Pipeline

```python
def retrieve_and_rerank(
    session,
    client,
    co_client,
    question: str,
    initial_k: int = 20,
    final_k: int = 5,
    threshold: float = 0.65,
) -> list[DocumentChunk]:

    # Stage 1: broad vector retrieval
    query_embedding = embed(question)
    candidates = retrieve_with_threshold(
        session, query_embedding, top_k=initial_k, threshold=threshold
    )

    if not candidates:
        return []

    # Stage 2: reranker precision pass
    ranked = rerank(query=question, chunks=candidates, top_k=final_k)

    # Optionally apply a minimum reranker score threshold
    MIN_RERANK_SCORE = 0.1
    return [r.chunk for r in ranked if r.rerank_score >= MIN_RERANK_SCORE]
```

---

## Reranking Thresholds

After reranking, you can apply a second threshold on the reranker score (independent of the embedding similarity threshold):

| Reranker score | Meaning |
|---------------|---------|
| `> 0.8` | Highly relevant — strong evidence |
| `0.3 – 0.8` | Moderately relevant — use with caution |
| `< 0.3` | Low relevance — likely not useful |

Set the minimum reranker threshold based on evaluation against your golden set (Chapter 3, doc 07).

---

## Impact on RAG Quality

| Metric | Without reranker | With reranker |
|--------|-----------------|--------------|
| Precision@5 | Medium | High |
| Hallucination rate | Higher | Lower |
| Latency | Lower | +100–500ms |
| Cost | Lower | +API cost (Cohere) or +compute (local) |

The latency and cost overhead are almost always worth it for production systems. Reranking is one of the highest-ROI improvements you can make to a RAG pipeline after the baseline is working.

---

## When to Skip Reranking

- **Latency is critical** (< 200ms SLA) and local rerankers are too slow.
- **The corpus is very small** (< 500 chunks) where vector search is already precise.
- **During initial prototyping** — establish the baseline with vector search alone first.

---

## Further Reading

- [Cohere — Rerank API](https://docs.cohere.com/reference/rerank)
- [Sentence Transformers — Cross-encoders](https://www.sbert.net/examples/applications/cross-encoder/README.html)
- [Pinecone — Reranking guide](https://www.pinecone.io/learn/series/rag/rerankers/)
- [BAAI BGE Reranker](https://huggingface.co/BAAI/bge-reranker-large)
