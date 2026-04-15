# Retrieval: Top-K, Metadata Filters, and Thresholds

Retrieval is the step that fetches relevant chunks from the vector store to populate the LLM's context. The quality of everything the model says depends directly on what gets retrieved — garbage in, garbage out. This document covers the three main levers: top-k, metadata filters, and similarity thresholds.

---

## The Retrieval Pipeline

```
User query (text)
      │
      ▼
[Embed query]  →  query_vector
      │
      ▼
[Vector store search]
  ├── Metadata pre-filter  (narrow the candidate pool)
  ├── Cosine distance sort (rank by similarity)
  └── Limit top-k          (return only the best N)
      │
      ▼
[Similarity threshold filter]  (drop chunks below min score)
      │
      ▼
Retrieved chunks  →  [inject into prompt]  →  LLM
```

---

## Top-K: How Many Chunks to Retrieve

`top_k` (or `n_results`) controls how many chunks are returned from the vector store and injected into the LLM's context.

### Choosing k

| k | Trade-off |
|---|-----------|
| Too low (1–2) | High precision but may miss the answer if it's in chunk 3 |
| Optimal (3–7) | Good balance for most use cases |
| Too high (20+) | High recall but injects noise, inflates context, increases cost and hallucination risk |

**Starting point:** `top_k=5`. Measure recall@k on your golden set (Chapter 3) and tune from there.

### k and context window budget

Each retrieved chunk consumes tokens in the LLM's context. Budget accordingly:

```
Context budget:     8,000 tokens
System prompt:      ~800 tokens
Conversation:       ~500 tokens
User question:      ~100 tokens
─────────────────────────────────
Available for RAG:  ~6,600 tokens

Chunk size: 512 tokens → max k ≈ 12
Chunk size: 1024 tokens → max k ≈ 6
```

```python
MAX_CONTEXT_TOKENS = 8_000
SYSTEM_PROMPT_TOKENS = 800
CHUNK_SIZE_TOKENS = 512

max_k = (MAX_CONTEXT_TOKENS - SYSTEM_PROMPT_TOKENS) // CHUNK_SIZE_TOKENS
# → 13 (leave margin for question + output)
```

### Implementation

```python
from sqlalchemy import select
from pgvector.sqlalchemy import Vector

def retrieve(session, query_embedding: list[float], top_k: int = 5) -> list[DocumentChunk]:
    return session.execute(
        select(DocumentChunk)
        .where(DocumentChunk.is_deprecated == False)
        .order_by(DocumentChunk.embedding.cosine_distance(query_embedding))
        .limit(top_k)
    ).scalars().all()
```

---

## Metadata Filters: Pre-Narrowing the Candidate Pool

Applying metadata filters before the vector search restricts retrieval to only the relevant subset of documents. This improves precision and enforces access control.

### Single filter

```python
def retrieve_by_type(session, query_embedding, doc_type: str, top_k: int = 5):
    return session.execute(
        select(DocumentChunk)
        .where(
            DocumentChunk.doc_type == doc_type,
            DocumentChunk.is_deprecated == False,
        )
        .order_by(DocumentChunk.embedding.cosine_distance(query_embedding))
        .limit(top_k)
    ).scalars().all()
```

### Multiple filters

```python
from sqlalchemy import and_

def retrieve_filtered(
    session,
    query_embedding: list[float],
    doc_type: str | None = None,
    language: str = "en",
    top_k: int = 5,
) -> list[DocumentChunk]:

    conditions = [
        DocumentChunk.is_deprecated == False,
        DocumentChunk.language == language,
    ]
    if doc_type:
        conditions.append(DocumentChunk.doc_type == doc_type)

    return session.execute(
        select(DocumentChunk)
        .where(and_(*conditions))
        .order_by(DocumentChunk.embedding.cosine_distance(query_embedding))
        .limit(top_k)
    ).scalars().all()
```

### Metadata filter anti-patterns

| Anti-pattern | Problem |
|-------------|---------|
| Filtering too aggressively | Empty result set — model abstains even when answer exists elsewhere |
| No filter on `is_deprecated` | Stale documents pollute results |
| Filtering inside Python after retrieval (post-filter) with small k | Filtered-out chunks waste retrieval slots; use SQL WHERE instead |
| Relying on tags stored in a JSON blob | Slower queries; hard to index properly |

---

## Similarity Thresholds: Dropping Low-Quality Results

A similarity threshold defines a **minimum cosine similarity score** a chunk must have to be included in the context. Chunks below the threshold are discarded, even if they are the "best" available.

### Why thresholds matter for hallucination prevention

Without a threshold, the model always receives `top_k` chunks — even when none of them are genuinely relevant. The model then attempts to answer from irrelevant context, often hallucinating.

```
Query:   "What is the maximum upload file size?"
Top-1:   similarity=0.43 → "Our pricing plans start at $9/month..."
Top-2:   similarity=0.41 → "We support all major file formats..."

Without threshold: LLM invents a file size limit.
With threshold=0.6: 0 chunks pass → abstention policy triggers.
```

### Choosing a threshold

| Threshold | Effect |
|-----------|--------|
| 0.0 | No filtering — always returns k chunks |
| 0.5 | Loose — retrieves loosely related content |
| 0.6–0.7 | **Recommended starting point** |
| 0.8 | Strict — only highly relevant chunks pass |
| 0.9+ | Very strict — expect frequent abstentions |

```python
SIMILARITY_THRESHOLD = 0.65

def retrieve_with_threshold(
    session,
    query_embedding: list[float],
    top_k: int = 5,
    threshold: float = SIMILARITY_THRESHOLD,
) -> list[DocumentChunk]:

    rows = session.execute(
        select(
            DocumentChunk,
            (1 - DocumentChunk.embedding.cosine_distance(query_embedding)).label("similarity"),
        )
        .where(DocumentChunk.is_deprecated == False)
        .order_by(DocumentChunk.embedding.cosine_distance(query_embedding))
        .limit(top_k * 3)  # fetch more, then threshold-filter
    ).all()

    return [
        row.DocumentChunk
        for row in rows
        if row.similarity >= threshold
    ][:top_k]
```

> Fetch `top_k * 2` or `top_k * 3` before threshold filtering to avoid returning too few results when many chunks are marginal.

### Threshold and abstention

Retrieval returning zero chunks (all below threshold) should trigger the **abstention policy** — the model responds with a predefined "I don't have enough information" message. This is a core requirement of the Chapter 2 project.

```python
def rag_answer(session, client, question: str) -> RAGResponse:
    query_embedding = embed(question)
    chunks = retrieve_with_threshold(session, query_embedding)

    if not chunks:
        return RAGResponse(
            answer="I don't have enough information to answer this question.",
            sources=[],
            abstained=True,
        )

    context = build_context(chunks)
    answer = generate_answer(client, question, context)

    return RAGResponse(
        answer=answer,
        sources=[SourceDocument(id=c.doc_id, path=c.doc_path) for c in chunks],
        abstained=False,
    )
```

---

## Putting It All Together

```python
from openai import OpenAI
from sqlalchemy.orm import Session

client = OpenAI()

def full_retrieval_pipeline(
    session: Session,
    question: str,
    doc_type: str | None = None,
    top_k: int = 5,
    threshold: float = 0.65,
) -> list[DocumentChunk]:

    # 1. Embed the query
    query_embedding = client.embeddings.create(
        input=question,
        model="text-embedding-3-small",
    ).data[0].embedding

    # 2. Build query with metadata pre-filter
    conditions = [DocumentChunk.is_deprecated == False]
    if doc_type:
        conditions.append(DocumentChunk.doc_type == doc_type)

    # 3. Fetch candidates with similarity score
    rows = session.execute(
        select(
            DocumentChunk,
            (1 - DocumentChunk.embedding.cosine_distance(query_embedding)).label("similarity"),
        )
        .where(and_(*conditions))
        .order_by(DocumentChunk.embedding.cosine_distance(query_embedding))
        .limit(top_k * 2)
    ).all()

    # 4. Apply threshold
    filtered = [
        row.DocumentChunk
        for row in rows
        if row.similarity >= threshold
    ]

    return filtered[:top_k]
```

---

## Retrieval Quality Checklist

- [ ] Start with `top_k=5`, tune based on recall@k metrics from your golden set.
- [ ] Always apply a similarity threshold — never send irrelevant chunks to the LLM.
- [ ] Use metadata pre-filters (SQL WHERE) rather than post-filters in Python.
- [ ] Handle the empty-result case explicitly — trigger abstention, not hallucination.
- [ ] Fetch `top_k * 2–3` before threshold filtering to avoid under-returning.
- [ ] Log similarity scores alongside retrieved chunks for debugging.

---

## Further Reading

- [pgvector — Querying docs](https://github.com/pgvector/pgvector#querying)
- [LlamaIndex — Retrieval strategies](https://docs.llamaindex.ai/en/stable/module_guides/querying/retriever/)
- [AI Engineer Roadmap — Pre-trained Models / RAG](https://roadmap.sh/ai-engineer)
