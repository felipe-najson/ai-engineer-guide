# Hybrid Retrieval: Combining Semantic and Keyword Search

Semantic (vector) search excels at understanding meaning and paraphrase. Keyword (lexical) search excels at exact matches — product codes, names, error codes, or specific technical terms. Hybrid retrieval combines both to cover what each method misses.

---

## Why Neither Method Alone is Sufficient

| Query | Vector search | Keyword search |
|-------|--------------|----------------|
| "How do I cancel my account?" | ✓ Good — semantic match | ✗ May miss if docs say "terminate subscription" |
| "Error code ERR_4021" | ✗ Poor — code has no semantic neighbors | ✓ Exact match |
| "What is the CEO's name?" | ✓ Moderate | ✓ Exact match on proper noun |
| "Plans for small businesses" | ✓ Good — semantic | ✗ Poor if docs use "SMB" |
| "GDPR compliance certificate" | ✗ Poor for exact phrase | ✓ Exact phrase match |

A hybrid approach retrieves from both methods and merges the results — combining recall from semantics with precision from keywords.

---

## Keyword Search: BM25

**BM25** (Best Match 25) is the standard lexical retrieval algorithm, used by Elasticsearch and PostgreSQL's full-text search. It ranks documents by term frequency and inverse document frequency (TF-IDF variant), with document length normalization.

### BM25 in Postgres (full-text search)

```sql
-- Add a search vector column
ALTER TABLE document_chunks ADD COLUMN fts_vector TSVECTOR;

-- Populate it
UPDATE document_chunks
SET fts_vector = to_tsvector('english', content);

-- Create GIN index for fast full-text search
CREATE INDEX idx_fts ON document_chunks USING GIN(fts_vector);

-- Query
SELECT id, doc_id, doc_path, content,
       ts_rank(fts_vector, query) AS bm25_score
FROM document_chunks,
     to_tsquery('english', 'refund & policy') AS query
WHERE fts_vector @@ query
ORDER BY bm25_score DESC
LIMIT 20;
```

### BM25 with rank_bm25 (Python, in-memory)

```python
from rank_bm25 import BM25Okapi
import nltk
nltk.download("punkt")

class BM25Index:
    def __init__(self, chunks: list[DocumentChunk]):
        self.chunks = chunks
        tokenized = [nltk.word_tokenize(c.content.lower()) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int = 20) -> list[tuple[DocumentChunk, float]]:
        tokens = nltk.word_tokenize(query.lower())
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(zip(self.chunks, scores), key=lambda x: x[1], reverse=True)
        return [(chunk, score) for chunk, score in ranked[:top_k] if score > 0]
```

---

## Merging Results: Reciprocal Rank Fusion (RRF)

After retrieving separate candidate lists from semantic and keyword search, you need to merge them into a single ranking. **Reciprocal Rank Fusion** is the standard method — it combines rankings without requiring score normalization.

### RRF formula

```
RRF_score(chunk) = Σ  1 / (k + rank_in_list_i)
```

Where `k` is a smoothing constant (default: 60), and the sum is over all retrieval lists. A chunk appearing at rank 1 in one list and rank 3 in another scores higher than one appearing at rank 10 in both.

```python
def reciprocal_rank_fusion(
    result_lists: list[list[tuple[str, float]]],  # list of (chunk_id, score) lists
    k: int = 60,
) -> dict[str, float]:
    rrf_scores: dict[str, float] = {}

    for results in result_lists:
        for rank, (chunk_id, _) in enumerate(results, start=1):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1 / (k + rank)

    return rrf_scores
```

### Full hybrid retrieval pipeline

```python
def hybrid_retrieve(
    session,
    bm25_index: BM25Index,
    query: str,
    top_k: int = 5,
    initial_k: int = 20,
) -> list[DocumentChunk]:

    # 1. Semantic retrieval
    query_embedding = embed(query)
    semantic_results = retrieve_top_n(session, query_embedding, n=initial_k)
    semantic_ranked = [(c.id, 1.0) for c in semantic_results]  # scores normalized later

    # 2. Keyword (BM25) retrieval
    bm25_results = bm25_index.search(query, top_k=initial_k)
    bm25_ranked = [(c.id, score) for c, score in bm25_results]

    # 3. Merge with RRF
    rrf = reciprocal_rank_fusion([semantic_ranked, bm25_ranked])

    # 4. Sort by RRF score and return top_k chunks
    sorted_ids = sorted(rrf, key=rrf.get, reverse=True)[:top_k * 2]

    chunk_map = {c.id: c for c in semantic_results + [c for c, _ in bm25_results]}
    merged = [chunk_map[cid] for cid in sorted_ids if cid in chunk_map]

    # 5. Optional: rerank the merged pool
    return rerank(query, merged, top_k=top_k)
```

---

## Weighted Hybrid (Alpha Blending)

An alternative to RRF: normalize both scores to [0, 1] and blend with a weight parameter `alpha`.

```
hybrid_score = alpha * semantic_score + (1 - alpha) * bm25_score
```

```python
import numpy as np

def normalize_scores(scores: list[float]) -> list[float]:
    min_s, max_s = min(scores), max(scores)
    if max_s == min_s:
        return [1.0] * len(scores)
    return [(s - min_s) / (max_s - min_s) for s in scores]

def alpha_blend_retrieve(
    session,
    bm25_index: BM25Index,
    query: str,
    alpha: float = 0.7,  # 0 = keyword only, 1 = semantic only
    top_k: int = 5,
    initial_k: int = 20,
) -> list[DocumentChunk]:

    query_embedding = embed(query)
    semantic_rows = retrieve_with_scores(session, query_embedding, n=initial_k)
    bm25_rows = bm25_index.search(query, top_k=initial_k)

    sem_chunks, sem_scores = zip(*semantic_rows) if semantic_rows else ([], [])
    bm25_chunks, bm25_scores = zip(*bm25_rows) if bm25_rows else ([], [])

    all_chunks = {c.id: c for c in list(sem_chunks) + list(bm25_chunks)}
    sem_norm = dict(zip([c.id for c in sem_chunks], normalize_scores(list(sem_scores))))
    bm25_norm = dict(zip([c.id for c in bm25_chunks], normalize_scores(list(bm25_scores))))

    hybrid_scores = {
        cid: alpha * sem_norm.get(cid, 0) + (1 - alpha) * bm25_norm.get(cid, 0)
        for cid in all_chunks
    }

    sorted_ids = sorted(hybrid_scores, key=hybrid_scores.get, reverse=True)[:top_k]
    return [all_chunks[cid] for cid in sorted_ids]
```

---

## When to Use Hybrid Retrieval

| Signal | Use hybrid |
|--------|-----------|
| Corpus contains product codes, error codes, IDs | ✓ |
| Users query with exact technical terms | ✓ |
| Low recall on semantic-only queries | ✓ |
| Small corpus (< 10K chunks) | ✗ Vector-only is likely sufficient |
| Purely conversational / conceptual questions | ✗ Vector-only may be better |

**Baseline first:** always measure recall@k with semantic-only retrieval before adding hybrid complexity. Add BM25 only if you can demonstrate improvement on your golden set.

---

## RRF vs Alpha Blending

| | RRF | Alpha blending |
|-|-----|---------------|
| Score normalization needed | No | Yes |
| Tunable weight | No (only k) | Yes (alpha) |
| Robustness | High | Sensitive to score distributions |
| Recommended for | Most cases | When you have a strong prior on relative importance |

**Default recommendation:** use RRF. It is simpler, requires no normalization, and is robust to score distribution differences between methods.

---

## Further Reading

- [Elasticsearch — Hybrid search with RRF](https://www.elastic.co/guide/en/elasticsearch/reference/current/rrf.html)
- [rank_bm25 Python library](https://github.com/dorianbrown/rank_bm25)
- [PostgreSQL — Full-text search](https://www.postgresql.org/docs/current/textsearch.html)
- [LangChain — Ensemble retriever (hybrid)](https://python.langchain.com/docs/how_to/ensemble_retriever/)
