# Embeddings: Semantic Representation, Limitations, and Failure Cases

Embeddings are the mathematical foundation of every RAG system. Understanding how they represent meaning — and where they break down — is essential before building any retrieval pipeline.

---

## What is an Embedding?

An **embedding** is a dense numerical vector (an array of floats) that encodes the semantic meaning of a piece of text. Similar texts produce vectors that are geometrically close; dissimilar texts produce vectors far apart.

```
"The dog chased the ball."  → [0.12, -0.84, 0.33, ..., 0.07]  (1536 dimensions)
"A puppy ran after a toy."  → [0.14, -0.81, 0.31, ..., 0.09]  ← close
"Quarterly revenue report." → [-0.72, 0.41, -0.18, ..., 0.55] ← far
```

The distance between two vectors (measured by cosine similarity or L2/Euclidean distance) is a proxy for semantic similarity.

---

## How Embedding Models Work

An embedding model is a neural network (often a transformer) fine-tuned on a contrastive learning objective: sentences with similar meaning should produce similar vectors, and dissimilar sentences should not.

```
Input text
    │
    ▼
Tokenizer (split into tokens)
    │
    ▼
Transformer encoder (multiple attention layers)
    │
    ▼
Pooling layer (mean or [CLS] token)
    │
    ▼
L2-normalized vector of fixed dimension
```

The final vector dimension varies by model: 384, 768, 1024, 1536, 3072.

---

## Common Embedding Models

| Model | Provider | Dimensions | Notes |
|-------|----------|-----------|-------|
| `text-embedding-3-small` | OpenAI | 1536 | Good quality/cost ratio for most use cases |
| `text-embedding-3-large` | OpenAI | 3072 | Higher quality, 2x cost |
| `text-embedding-ada-002` | OpenAI | 1536 | Legacy; superseded by v3 |
| `nomic-embed-text` | Ollama (local) | 768 | Open-source, free to run locally |
| `all-MiniLM-L6-v2` | HuggingFace | 384 | Lightweight, fast, good for local dev |
| `mxbai-embed-large` | Ollama (local) | 1024 | Strong open-source option |

---

## Generating Embeddings (Python)

### OpenAI

```python
from openai import OpenAI

client = OpenAI()

def embed(text: str, model: str = "text-embedding-3-small") -> list[float]:
    response = client.embeddings.create(input=text, model=model)
    return response.data[0].embedding

# Batch embedding (more efficient than calling one by one)
def embed_batch(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    response = client.embeddings.create(input=texts, model=model)
    return [item.embedding for item in response.data]
```

### Local model via Ollama

```python
import ollama

def embed_local(text: str, model: str = "nomic-embed-text") -> list[float]:
    response = ollama.embeddings(model=model, prompt=text)
    return response["embedding"]
```

---

## Measuring Similarity

The most common similarity metric for embeddings is **cosine similarity** — it measures the angle between two vectors, ignoring magnitude.

```python
import numpy as np

def cosine_similarity(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

v1 = embed("The dog chased the ball.")
v2 = embed("A puppy ran after a toy.")
v3 = embed("Quarterly revenue report.")

print(cosine_similarity(v1, v2))  # e.g. 0.91 — semantically close
print(cosine_similarity(v1, v3))  # e.g. 0.21 — semantically distant
```

Score ranges:
- `0.9–1.0` → nearly identical meaning
- `0.7–0.9` → related topic
- `0.5–0.7` → loosely related
- `< 0.5`   → likely unrelated

---

## Limitations

Knowing the limitations of embeddings prevents over-trusting retrieval results.

### 1. Context window constraint

Most embedding models have a **token limit** (commonly 512 or 8192 tokens). Text beyond that limit is either truncated or ignored. This is why **chunking** (Chapter 2, doc 02) is necessary — you must split documents before embedding.

```python
# text-embedding-3-small has an 8191 token limit
# If your chunk is longer, it gets silently truncated
```

### 2. Semantic compression loses detail

Embedding a 500-token chunk into a 1536-dimension vector inevitably loses detail. A query about a very specific fact may not rank the correct chunk highly if the chunk also covers many other topics.

### 3. Out-of-domain vocabulary

Embedding models are trained on general text corpora. They may poorly represent:
- Technical jargon, proprietary product names, or internal acronyms.
- Code snippets (though code-specific models exist: `text-embedding-3-large` handles code reasonably well).
- Non-English text (use multilingual models like `multilingual-e5-large` for non-English content).

### 4. Semantic similarity ≠ answer relevance

A chunk can be semantically close to a query without actually containing the answer.

**Query:** "What is the refund deadline?"
**High-similarity chunk:** "Our refund policy is designed to be customer-friendly and fair." (mentions refund but gives no deadline)
**Low-similarity chunk:** "Refunds must be requested within 30 days of purchase." (the actual answer)

This is why **reranking** (Chapter 3) exists — to re-score retrieved chunks based on actual answer relevance, not just embedding distance.

### 5. Negation blindness

Embeddings often score negations as similar to the positive statement:

```
"The service is available 24/7."
"The service is NOT available 24/7."
```

These two sentences may have similar embeddings because they share most tokens. Never rely on embeddings alone for safety-critical filters.

### 6. Stale embeddings after model updates

If you upgrade the embedding model, **all existing embeddings must be re-generated**. Mixing vectors from different models in the same index produces incorrect similarity scores.

---

## Failure Cases Checklist

| Failure | Symptom | Mitigation |
|---------|---------|-----------|
| Long chunks truncated | Retrieval misses key information at end of chunk | Keep chunks within model token limit |
| Domain-specific jargon | Low similarity scores for relevant documents | Fine-tune or use domain-specific model |
| Negation blindness | Incorrect retrieval for negated queries | Add keyword filters or reranking |
| Stale index | Incorrect results after model upgrade | Re-embed all documents after model change |
| Embedding model mismatch | Query/document vectors incomparable | Use the same model for both query and documents |
| Generic chunk topics | Low precision — many chunks score "medium" | Improve chunking strategy |

---

## Quick Reference

```python
from openai import OpenAI
import numpy as np

client = OpenAI()

def semantic_search(query: str, documents: list[str], top_k: int = 3) -> list[tuple[str, float]]:
    query_vec = np.array(client.embeddings.create(
        input=query, model="text-embedding-3-small"
    ).data[0].embedding)

    doc_vecs = [
        np.array(item.embedding)
        for item in client.embeddings.create(
            input=documents, model="text-embedding-3-small"
        ).data
    ]

    scores = [
        float(np.dot(query_vec, dv) / (np.linalg.norm(query_vec) * np.linalg.norm(dv)))
        for dv in doc_vecs
    ]

    ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]
```

---

## Further Reading

- [OpenAI — Embeddings guide](https://platform.openai.com/docs/guides/embeddings)
- [Sentence Transformers — Model hub](https://www.sbert.net/docs/pretrained_models.html)
- [AI Agents Roadmap — Embeddings node](https://roadmap.sh/ai-agents)
- [Hugging Face MTEB — Embedding model leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
