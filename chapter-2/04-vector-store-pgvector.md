# Vector Store in Postgres: pgvector, Indexes, and Similarity Metrics

pgvector is a Postgres extension that adds a native vector data type and similarity search operators. It lets you store embeddings directly alongside your relational data, keeping your RAG stack simple — one database, one query language, no external vector service.

---

## Why pgvector

| Consideration | pgvector | Dedicated vector DB (e.g. Chroma, Pinecone) |
|--------------|---------|---------------------------------------------|
| Infrastructure | Already have Postgres | New service to operate |
| Relational joins | Native SQL | Requires separate queries |
| Metadata filtering | SQL WHERE clauses | Proprietary filter DSL |
| Scale (< 1M vectors) | Excellent | Overkill |
| Scale (> 1M vectors) | Needs tuning / partitioning | Native horizontal scaling |
| Transactions | ACID | Varies |

**Rule of thumb:** use pgvector when your document corpus is under ~1 million chunks and you want to keep infrastructure simple. Switch to Chroma, Weaviate, or Pinecone when you need horizontal scaling or ANN performance at tens of millions of vectors.

---

## Setup

### Install the extension

```sql
-- Run once per database
CREATE EXTENSION IF NOT EXISTS vector;
```

### Docker Compose (local development)

```yaml
services:
  postgres:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_USER: rag
      POSTGRES_PASSWORD: rag
      POSTGRES_DB: ragdb
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data

volumes:
  pgdata:
```

---

## Schema Design

```sql
CREATE TABLE document_chunks (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id      TEXT NOT NULL,
    doc_path    TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    heading     TEXT,
    content     TEXT NOT NULL,
    doc_type    TEXT NOT NULL DEFAULT 'general',
    language    TEXT NOT NULL DEFAULT 'en',
    is_deprecated BOOLEAN NOT NULL DEFAULT FALSE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- The embedding vector (dimension must match your model)
    embedding   VECTOR(1536)  -- text-embedding-3-small
);
```

**Important:** the dimension in `VECTOR(N)` must exactly match the output dimension of your embedding model. Mixing dimensions causes errors.

| Model | Dimension |
|-------|-----------|
| `text-embedding-3-small` | 1536 |
| `text-embedding-3-large` | 3072 |
| `text-embedding-ada-002` | 1536 |
| `nomic-embed-text` | 768 |
| `all-MiniLM-L6-v2` | 384 |

---

## Similarity Metrics and Distance Operators

pgvector supports three distance operators. The right choice depends on your embedding model.

| Operator | Distance type | SQL operator | Best for |
|----------|--------------|-------------|----------|
| `<->` | L2 (Euclidean) | `embedding <-> query` | Raw distance between vectors |
| `<#>` | Negative inner product | `embedding <#> query` | Normalized vectors (inner product = cosine) |
| `<=>` | Cosine distance | `embedding <=> query` | **Most common — use this** |

### Cosine distance vs cosine similarity

Cosine **distance** = `1 - cosine_similarity`. Smaller distance = more similar. pgvector's `<=>` operator returns cosine distance.

```sql
-- Retrieve top 5 most similar chunks to a query vector
-- Lower <=> value = more similar
SELECT
    id,
    doc_id,
    doc_path,
    heading,
    content,
    1 - (embedding <=> '[0.12, -0.84, ...]'::VECTOR) AS similarity
FROM document_chunks
WHERE is_deprecated = FALSE
ORDER BY embedding <=> '[0.12, -0.84, ...]'::VECTOR
LIMIT 5;
```

---

## Indexes

Without an index, similarity search performs an **exact search** (scans all rows). This is accurate but slow at scale.

### IVFFlat — Inverted File Index (approximate)

Divides vectors into `lists` clusters; at query time searches only the nearest `probes` clusters.

```sql
-- Build after inserting data (not before — needs rows to cluster)
CREATE INDEX ON document_chunks
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- At query time, control accuracy vs speed trade-off
SET ivfflat.probes = 10;  -- higher = more accurate, slower
```

| `lists` | `probes` | Recall | Speed |
|---------|---------|--------|-------|
| 100 | 1 | ~70% | Fastest |
| 100 | 10 | ~90% | Fast |
| 100 | 100 | ~99% | Slow (approaches exact) |

**When to use:** > 100K rows where exact search latency is too high.

### HNSW — Hierarchical Navigable Small World (approximate, recommended)

A graph-based ANN index. Generally faster queries and higher recall than IVFFlat, at the cost of more memory and slower build time.

```sql
CREATE INDEX ON document_chunks
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- At query time
SET hnsw.ef_search = 40;  -- higher = more accurate, slower
```

| Parameter | Description | Typical value |
|-----------|-------------|--------------|
| `m` | Connections per node (affects memory) | 8–64 |
| `ef_construction` | Build-time search width (accuracy of index) | 32–200 |
| `ef_search` | Query-time search width | 16–100 |

**When to use:** production systems with > 500K rows and latency requirements.

### No index (exact search)

```sql
-- No index needed — default behavior
SELECT ... ORDER BY embedding <=> $1 LIMIT 5;
```

**When to use:** < 100K rows, or during development / evaluation.

---

## Python Integration (SQLAlchemy + pgvector)

```python
from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, String, Integer, Boolean, Text
from sqlalchemy.orm import DeclarativeBase, Session
from sqlalchemy import create_engine

class Base(DeclarativeBase):
    pass

class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id          = Column(String, primary_key=True)
    doc_id      = Column(String, nullable=False)
    doc_path    = Column(String, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    heading     = Column(String)
    content     = Column(Text, nullable=False)
    doc_type    = Column(String, default="general")
    language    = Column(String, default="en")
    is_deprecated = Column(Boolean, default=False)
    embedding   = Column(Vector(1536))

engine = create_engine("postgresql://rag:rag@localhost:5432/ragdb")
Base.metadata.create_all(engine)
```

### Inserting chunks

```python
from openai import OpenAI
import uuid

client = OpenAI()

def ingest_chunk(session: Session, doc_id: str, doc_path: str, chunk_index: int, text: str):
    embedding = client.embeddings.create(
        input=text,
        model="text-embedding-3-small",
    ).data[0].embedding

    chunk = DocumentChunk(
        id=str(uuid.uuid4()),
        doc_id=doc_id,
        doc_path=doc_path,
        chunk_index=chunk_index,
        content=text,
        embedding=embedding,
    )
    session.add(chunk)
    session.commit()
```

### Querying

```python
from sqlalchemy import select, and_
from pgvector.sqlalchemy import Vector

def search(session: Session, query: str, doc_type: str | None = None, top_k: int = 5):
    query_embedding = client.embeddings.create(
        input=query,
        model="text-embedding-3-small",
    ).data[0].embedding

    stmt = (
        select(DocumentChunk)
        .where(DocumentChunk.is_deprecated == False)
        .order_by(DocumentChunk.embedding.cosine_distance(query_embedding))
        .limit(top_k)
    )

    if doc_type:
        stmt = stmt.where(DocumentChunk.doc_type == doc_type)

    return session.execute(stmt).scalars().all()
```

---

## Chroma: When to Move Beyond pgvector

[Chroma](https://www.trychroma.com/) is a purpose-built vector database. Consider it when:

- **Volume exceeds ~1M chunks** and HNSW index build times become prohibitive.
- **You don't already have Postgres** and want a zero-config local vector store.
- **Rapid prototyping** — Chroma runs in-memory with no external dependencies.

```python
import chromadb
from openai import OpenAI

client = OpenAI()
chroma = chromadb.Client()  # in-memory; use chromadb.PersistentClient("./db") for persistence

collection = chroma.create_collection("docs")

# Add chunks
collection.add(
    ids=["chunk_001", "chunk_002"],
    documents=["text of chunk 1", "text of chunk 2"],
    embeddings=[embed("text of chunk 1"), embed("text of chunk 2")],
    metadatas=[{"doc_type": "policy"}, {"doc_type": "faq"}],
)

# Query
results = collection.query(
    query_embeddings=[embed("What is the refund policy?")],
    n_results=3,
    where={"doc_type": "policy"},
)
```

---

## Operational Checklist

- [ ] Dimension in `VECTOR(N)` matches your embedding model exactly.
- [ ] Create HNSW or IVFFlat index once the corpus exceeds ~100K chunks.
- [ ] Use `<=>` (cosine distance) unless your embedding model documentation specifies otherwise.
- [ ] Include all filter fields as native SQL columns (not inside a JSON blob).
- [ ] Back up your Postgres instance — losing the vector store means re-embedding all documents.
- [ ] Track which embedding model was used to generate each chunk (`embedding_model` column).

---

## Further Reading

- [pgvector GitHub](https://github.com/pgvector/pgvector)
- [pgvector-python](https://github.com/pgvector/pgvector-python)
- [Chroma documentation](https://docs.trychroma.com/)
- [AI Agents Roadmap — Vector Databases node](https://roadmap.sh/ai-agents)
- [Supabase — pgvector guide](https://supabase.com/docs/guides/ai/vector-columns)
