# Metadata: Design of Useful Fields for Filtering and Traceability

Metadata is the structured information stored alongside each chunk's embedding. It turns a vector store from a pure similarity engine into a filterable, traceable knowledge base — enabling you to restrict retrieval to the right subset of documents before or after the vector search.

---

## Why Metadata is Not Optional

Consider two questions sent to the same RAG system:

- *"What is the refund policy?"* → should retrieve from the customer support docs
- *"What is the refund policy for enterprise customers?"* → should retrieve from the enterprise contracts section

Without metadata filters, both queries receive the same pool of candidates. With metadata, you can pre-filter: `document_type = "support"` or `customer_tier = "enterprise"`. This improves both **precision** (fewer irrelevant chunks) and **safety** (users cannot inadvertently receive data outside their access scope).

---

## The Two Roles of Metadata

| Role | Description |
|------|-------------|
| **Filtering** | Narrow the retrieval pool before (pre-filtering) or after (post-filtering) the vector search |
| **Traceability** | Attach source information to every chunk so citations can be returned to the user |

---

## Core Metadata Fields (Minimum Viable Schema)

Every chunk should carry at minimum:

```python
from dataclasses import dataclass, field
from datetime import datetime

@dataclass
class ChunkMetadata:
    # Identity
    chunk_id: str          # unique identifier, e.g. "doc_001_chunk_003"
    doc_id: str            # parent document identifier
    doc_path: str          # file path or URL, e.g. "docs/refund-policy.md"

    # Traceability
    chunk_index: int       # position within the document (0-based)
    start_char: int        # character offset in the original document

    # Filtering
    doc_type: str          # e.g. "policy", "faq", "contract", "changelog"
    language: str          # e.g. "en", "es"
    created_at: datetime   # document creation/ingestion date

    # Optional but recommended
    heading: str | None = None   # section heading above this chunk
    page_number: int | None = None
    author: str | None = None
    tags: list[str] = field(default_factory=list)
```

---

## Designing Metadata for Filtering

### Principle 1: Filter fields should have low cardinality

Fields used for filtering work best when their value set is bounded and known. High-cardinality fields (like free-form text) cannot be efficiently filtered.

| Good filter field | Bad filter field |
|-------------------|-----------------|
| `doc_type: "policy"` | `summary: "This document covers..."` |
| `language: "en"` | `keywords: "free text tags"` |
| `department: "hr"` | `content_preview: first 200 chars` |
| `version: "2024-Q4"` | `author_bio: "Jane is a..."` |

### Principle 2: Align fields with your query patterns

Design metadata based on the filtering questions your application will ask:

| Application query pattern | Required metadata field |
|--------------------------|------------------------|
| "Only search HR documents" | `department` |
| "Only search recent documents" | `created_at` |
| "Only search for this user's documents" | `owner_id` |
| "Exclude deprecated docs" | `is_deprecated: bool` |
| "Search only English content" | `language` |

### Principle 3: Denormalize for retrieval speed

Don't rely on joining metadata from a separate table at query time. Store all filter-relevant fields directly on the chunk record in the vector store.

---

## Metadata Schema Examples by Domain

### Customer support documentation

```python
{
    "chunk_id": "support_doc_042_chunk_005",
    "doc_id": "support_doc_042",
    "doc_path": "support/billing/refund-policy.md",
    "doc_type": "policy",
    "product": "premium_plan",
    "language": "en",
    "version": "2024-Q4",
    "is_deprecated": False,
    "heading": "Refund Eligibility",
    "chunk_index": 5,
    "created_at": "2024-10-01T00:00:00Z",
}
```

### Internal technical knowledge base

```python
{
    "chunk_id": "runbook_032_chunk_002",
    "doc_id": "runbook_032",
    "doc_path": "runbooks/database/postgres-recovery.md",
    "doc_type": "runbook",
    "team": "platform",
    "severity": "critical",
    "service": "postgres",
    "tags": ["disaster-recovery", "database", "on-call"],
    "heading": "Step 3: Point-in-Time Recovery",
    "chunk_index": 2,
    "last_reviewed": "2024-09-15T00:00:00Z",
}
```

### Legal contracts

```python
{
    "chunk_id": "contract_007_chunk_011",
    "doc_id": "contract_007",
    "doc_path": "contracts/enterprise/acme-corp-2024.pdf",
    "doc_type": "contract",
    "client_id": "acme_corp",
    "contract_type": "enterprise_saas",
    "effective_date": "2024-01-01",
    "expiry_date": "2025-01-01",
    "jurisdiction": "US-CA",
    "heading": "Limitation of Liability",
    "page_number": 12,
    "chunk_index": 11,
}
```

---

## Using Metadata in Retrieval

### Pre-filtering (filter before vector search)

The vector store receives a metadata filter expression alongside the query embedding. Only chunks matching the filter are considered as candidates.

```python
# pgvector + SQLAlchemy example
from sqlalchemy import select, and_

results = session.execute(
    select(ChunkRecord)
    .where(and_(
        ChunkRecord.doc_type == "policy",
        ChunkRecord.language == "en",
        ChunkRecord.is_deprecated == False,
    ))
    .order_by(ChunkRecord.embedding.cosine_distance(query_vector))
    .limit(5)
).scalars().all()
```

```python
# Chroma example
results = collection.query(
    query_embeddings=[query_vector],
    n_results=5,
    where={
        "$and": [
            {"doc_type": {"$eq": "policy"}},
            {"language": {"$eq": "en"}},
            {"is_deprecated": {"$eq": False}},
        ]
    }
)
```

### Post-filtering (filter after vector search)

Retrieve top-k candidates by similarity, then filter by metadata in Python. Simpler to implement but wastes retrieval slots on irrelevant results.

```python
raw_results = vector_store.similarity_search(query, k=20)

filtered = [
    r for r in raw_results
    if r.metadata["doc_type"] == "policy"
    and not r.metadata["is_deprecated"]
][:5]
```

**Prefer pre-filtering** for production systems — it's faster and avoids wasting k slots.

---

## Metadata for Traceability (Citations)

The project contract for Chapter 2 requires returning `sources` (array of `{id, path}`) with every answer. This is only possible if metadata is correctly stored and returned alongside each retrieved chunk.

```python
from pydantic import BaseModel

class SourceDocument(BaseModel):
    id: str
    path: str
    heading: str | None = None
    chunk_index: int

class RAGResponse(BaseModel):
    answer: str
    sources: list[SourceDocument]

def build_response(answer: str, retrieved_chunks: list) -> RAGResponse:
    sources = [
        SourceDocument(
            id=chunk.metadata["doc_id"],
            path=chunk.metadata["doc_path"],
            heading=chunk.metadata.get("heading"),
            chunk_index=chunk.metadata["chunk_index"],
        )
        for chunk in retrieved_chunks
    ]
    return RAGResponse(answer=answer, sources=sources)
```

---

## Metadata Pitfalls

| Pitfall | Consequence | Fix |
|---------|------------|-----|
| No `doc_path` stored | Cannot cite sources | Always include path at ingestion time |
| Mutable metadata not updated | Stale filters (e.g. deprecated docs still retrieved) | Re-index or update metadata on document change |
| Free-text filter fields | Filtering fails or is inconsistent | Use enums or controlled vocabularies |
| Metadata stored only in a separate DB | Slower queries, join complexity | Denormalize into the vector store record |
| Missing `chunk_index` | Cannot reconstruct document order | Always store position in the original document |

---

## Further Reading

- [pgvector — Filtering with metadata](https://github.com/pgvector/pgvector)
- [Chroma — Where filters](https://docs.trychroma.com/guides#using-where-filters)
- [LlamaIndex — Metadata filtering](https://docs.llamaindex.ai/en/stable/module_guides/querying/node_postprocessors/node_postprocessors/)
- [Weaviate — Metadata and filtering concepts](https://weaviate.io/developers/weaviate/concepts/filtering)
