# Chunking: Strategies for Splitting Documents Before Embedding

Chunking is the process of splitting source documents into smaller pieces before embedding and storing them in a vector store. The chunk is the atomic unit of retrieval — the model can only see what you retrieve, so chunk quality directly determines answer quality.

---

## Why Chunking Matters

Embedding models have token limits (typically 512–8192 tokens). More importantly, embedding a 10-page document into a single vector produces a semantically diluted representation — retrieval becomes imprecise.

Chunking solves two problems:
1. **Token limit compliance**: keeps each piece within the model's input window.
2. **Retrieval precision**: smaller, focused chunks rank more accurately against specific queries.

The trade-off: chunks that are too small lose context; chunks that are too large dilute the signal.

---

## Strategy 1: Fixed-Size Chunking

Split text into chunks of N tokens (or characters), optionally with overlap between consecutive chunks.

```
Document:  [... token 1 ... token 512 ... token 1024 ... token 1536 ...]
Chunks:     [1–512]  [385–896]  [769–1280]  [1153–1536]
                  ↑overlap↑  ↑overlap↑   ↑overlap↑
```

### Parameters

| Parameter | Typical range | Effect |
|-----------|--------------|--------|
| `chunk_size` | 256–1024 tokens | Larger = more context per chunk, lower precision |
| `chunk_overlap` | 10–20% of chunk_size | Prevents answers from being cut at chunk boundaries |

### When to use

- Plain-text documents with no clear structural boundaries (logs, transcripts, free-form notes).
- Quick baseline — always implement this first, then improve if needed.
- Large corpora where structural parsing would be too slow.

### Implementation (LangChain)

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,       # characters (not tokens — approximate)
    chunk_overlap=64,
    separators=["\n\n", "\n", ". ", " ", ""],  # tries these in order
)

chunks = splitter.split_text(document_text)
```

### Implementation (token-aware, with tiktoken)

```python
from langchain_text_splitters import TokenTextSplitter

splitter = TokenTextSplitter(
    encoding_name="cl100k_base",  # matches text-embedding-3-small
    chunk_size=512,
    chunk_overlap=50,
)

chunks = splitter.split_text(document_text)
```

---

## Strategy 2: Structure-Based Chunking

Split based on the document's logical structure: headings, paragraphs, sections, or code blocks. Each chunk maps to a meaningful semantic unit.

### Markdown / heading-based

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

headers_to_split_on = [
    ("#",  "h1"),
    ("##", "h2"),
    ("###","h3"),
]

splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
chunks = splitter.split_text(markdown_document)

# Each chunk carries header metadata:
# chunk.metadata = {"h1": "Installation", "h2": "Requirements"}
```

### HTML / web pages

```python
from langchain_text_splitters import HTMLHeaderTextSplitter

splitter = HTMLHeaderTextSplitter(headers_to_split_on=[("h1","h1"), ("h2","h2")])
chunks = splitter.split_text_from_url("https://docs.example.com/api")
```

### When to use

- Documentation, wikis, Notion exports, READMEs (Markdown).
- Technical manuals or structured reports (HTML, PDF with headings).
- Any document where section boundaries correspond to topic shifts.

### Advantage over fixed-size

Chunks align with natural topic boundaries, reducing the risk of an answer being split across two chunks.

---

## Strategy 3: Sentence / Paragraph Chunking

Split on sentence or paragraph boundaries. Produces chunks that are grammatically complete units.

```python
import nltk
nltk.download("punkt")

from langchain_text_splitters import NLTKTextSplitter

splitter = NLTKTextSplitter(chunk_size=300)
chunks = splitter.split_text(document_text)
```

### When to use

- News articles, blog posts, emails.
- Short documents where semantic coherence per sentence is important.
- When you need very fine-grained retrieval precision.

---

## Strategy 4: Semantic Chunking

Instead of a fixed rule, use embeddings to detect where the topic changes and split at those "semantic breakpoints."

```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

splitter = SemanticChunker(
    embeddings=OpenAIEmbeddings(model="text-embedding-3-small"),
    breakpoint_threshold_type="percentile",  # or "standard_deviation"
    breakpoint_threshold_amount=95,
)

chunks = splitter.split_text(document_text)
```

### When to use

- Long, heterogeneous documents covering multiple topics (e.g. a report that jumps between finance, operations, and HR).
- When structural signals (headings, paragraphs) are absent or unreliable.

### Trade-off

Requires embedding every sentence during ingestion (slower, higher cost). Retrieval quality improvements are significant for the right document types.

---

## Strategy Comparison

| Strategy | Chunk boundaries | Best for | Precision | Cost/Complexity |
|----------|-----------------|----------|-----------|----------------|
| Fixed-size | Every N tokens | All documents (baseline) | Medium | Low |
| Structure-based | Headings / tags | Markdown, HTML, docs | High | Medium |
| Sentence/paragraph | Sentence boundaries | Articles, emails | High | Low |
| Semantic | Topic shifts | Long mixed-topic docs | Very high | High |

---

## Overlap: Why It Matters

Without overlap, an answer that spans the boundary between two chunks may never be retrievable:

```
Chunk A: "...the refund must be initiated within"
Chunk B: "30 days of the purchase date..."
```

With overlap, the boundary region appears in both chunks, ensuring the complete sentence exists somewhere:

```
Chunk A: "...the refund must be initiated within 30 days of"
Chunk B: "...initiated within 30 days of the purchase date..."
```

**Rule of thumb:** overlap of 10–20% of chunk size is a safe default.

---

## Choosing Chunk Size: Impact on RAG Quality

| Chunk size | Retrieval precision | Context richness | Hallucination risk |
|------------|--------------------|-----------------|--------------------|
| Very small (64–128 tokens) | High | Low — may lack context | Medium (answer may be missing) |
| Small (256–512 tokens) | Good | Adequate | Low |
| Medium (512–1024 tokens) | Medium | Good | Low |
| Large (1024–2048 tokens) | Low | Rich | Higher (more noise) |

**Practical starting point:** 512 tokens with 10% overlap. Measure recall@k on your golden set (Chapter 3), then tune.

---

## Preserving Chunk Provenance

Always store metadata with each chunk so you can cite the source later (required by the project contract):

```python
from dataclasses import dataclass

@dataclass
class Chunk:
    text: str
    doc_id: str          # e.g. "doc_001"
    doc_path: str        # e.g. "docs/refund-policy.md"
    chunk_index: int     # position within the document
    start_char: int      # character offset in original document
    heading: str | None  # section heading if available

def chunk_document(doc_id: str, doc_path: str, text: str) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)
    raw_chunks = splitter.split_text(text)
    return [
        Chunk(
            text=chunk,
            doc_id=doc_id,
            doc_path=doc_path,
            chunk_index=i,
            start_char=text.find(chunk),
            heading=None,
        )
        for i, chunk in enumerate(raw_chunks)
    ]
```

---

## Further Reading

- [LangChain — Text splitters](https://python.langchain.com/docs/concepts/text_splitters/)
- [LlamaIndex — Node parsers / chunking](https://docs.llamaindex.ai/en/stable/module_guides/loading/node_parsers/)
- [Chunking strategies for RAG (Pinecone blog)](https://www.pinecone.io/learn/chunking-strategies/)
