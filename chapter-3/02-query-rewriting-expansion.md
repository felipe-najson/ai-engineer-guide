# Query Rewriting and Expansion: Generating More Effective Retrieval Queries

The user's raw question is often a poor retrieval query. It may be ambiguous, too short, use different vocabulary than the documents, or rely on conversational context not visible to the retriever. Query rewriting and expansion bridge the gap between what the user says and what the vector store needs to match.

---

## The Problem with Raw Queries

```
User question: "What about the enterprise tier?"
  ↑ Missing context: "what about" what? Relies on previous conversation turn.

User question: "Refund?"
  ↑ Too short: no verb, no context — poor embedding signal.

User question: "Can I get my money back if the product doesn't work?"
  ↑ Vocabulary mismatch: docs use "refund policy" and "return eligibility" — not "money back".
```

All three will retrieve suboptimal results when used directly as the search query.

---

## Technique 1: Query Rewriting

Rewrite the user's question into a cleaner, more retrieval-optimized form — typically longer, more explicit, and using terminology aligned with the document corpus.

### Standalone question rewriting (multi-turn conversations)

In a multi-turn conversation, references like "it", "that", or "the previous plan" break retrieval because the vector store has no conversation context. Rewrite the question as a standalone, self-contained query.

```python
from openai import OpenAI

client = OpenAI()

REWRITE_PROMPT = """
Given a conversation history and a follow-up question, rewrite the follow-up question
as a standalone question that can be understood without the conversation context.
Return only the rewritten question — no explanation, no preamble.
"""

def rewrite_as_standalone(history: list[dict], question: str) -> str:
    history_text = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in history
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",   # cheaper model is fine for this task
        temperature=0.0,
        messages=[
            {"role": "system", "content": REWRITE_PROMPT},
            {"role": "user",   "content": f"Conversation:\n{history_text}\n\nFollow-up: {question}"},
        ],
    )
    return response.choices[0].message.content.strip()
```

**Example:**

```
History:
  User: "Tell me about the Pro plan."
  Assistant: "The Pro plan includes..."

Follow-up: "What about the refund policy for it?"

Rewritten: "What is the refund policy for the Pro plan?"
```

### Vocabulary alignment rewriting

Expand domain-specific shorthand or colloquial phrasing to match document vocabulary.

```python
VOCAB_REWRITE_PROMPT = """
You are a search query optimizer for a customer support knowledge base.
Rewrite the user's question to use formal, precise language that is more likely
to match technical documentation. Expand abbreviations, replace slang, and add
relevant context terms. Return only the rewritten query.
"""

def rewrite_for_vocab(question: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[
            {"role": "system", "content": VOCAB_REWRITE_PROMPT},
            {"role": "user",   "content": question},
        ],
    )
    return response.choices[0].message.content.strip()
```

**Example:**

```
Input:  "Can I get my money back if the product doesn't work?"
Output: "What is the refund eligibility policy for defective or non-functional products?"
```

---

## Technique 2: Query Expansion (HyDE and Multi-Query)

### HyDE — Hypothetical Document Embeddings

Instead of embedding the short user question, generate a **hypothetical answer** (as if it came from the documents), then embed that. The hypothesis embedding is often closer to real document embeddings than the question embedding.

```
Question: "What is the cancellation policy?"
                │
                ▼
        LLM generates a hypothetical answer:
        "Subscriptions can be cancelled at any time from the account settings.
         Cancellations take effect at the end of the current billing period.
         No refunds are issued for partial months."
                │
                ▼
        Embed the hypothesis → better vector match to real document chunks
```

```python
HYDE_PROMPT = """
Write a short, factual paragraph that would appear in product documentation
and directly answers the following question. Write as if it's part of an official
support article. Do not say you are guessing — write it as fact.
"""

def hyde_embed(question: str) -> list[float]:
    hypothesis = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[
            {"role": "system", "content": HYDE_PROMPT},
            {"role": "user",   "content": question},
        ],
    ).choices[0].message.content.strip()

    return embed(hypothesis)   # embed the hypothesis, not the question
```

**Trade-off:** adds one LLM call per query. Significant recall improvement for factual Q&A workloads.

### Multi-query expansion

Generate multiple reformulations of the same question, retrieve for each, then deduplicate and merge results. Increases recall by covering different vocabulary paths.

```python
from pydantic import BaseModel

class QueryVariants(BaseModel):
    queries: list[str]

MULTI_QUERY_PROMPT = """
Generate {n} different search queries that all aim to retrieve information
relevant to answering the user's question. Each query should use different
wording, synonyms, or angles to maximize coverage.
Return a JSON object with a "queries" array.
"""

def expand_query(question: str, n: int = 3) -> list[str]:
    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        temperature=0.3,
        messages=[
            {"role": "system", "content": MULTI_QUERY_PROMPT.format(n=n)},
            {"role": "user",   "content": question},
        ],
        response_format=QueryVariants,
    )
    variants = response.choices[0].message.parsed.queries
    return [question] + variants  # always include the original


def multi_query_retrieve(session, question: str, top_k: int = 5) -> list[DocumentChunk]:
    queries = expand_query(question, n=3)

    seen_ids: set[str] = set()
    all_chunks: list[DocumentChunk] = []

    for q in queries:
        qvec = embed(q)
        chunks = retrieve_with_threshold(session, qvec, top_k=top_k)
        for chunk in chunks:
            if chunk.id not in seen_ids:
                seen_ids.add(chunk.id)
                all_chunks.append(chunk)

    # Re-rank the merged pool to get the best final top_k
    return rerank(question, all_chunks, top_k=top_k)
```

---

## Technique 3: Step-Back Prompting

For complex questions, generate a more general "step-back" question first to retrieve foundational context, then combine with the specific answer.

```python
STEPBACK_PROMPT = """
Given a specific question, generate a more general "step-back" question
that captures the broader concept behind it. This helps retrieve foundational
background information.
"""

def stepback_query(question: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[
            {"role": "system", "content": STEPBACK_PROMPT},
            {"role": "user",   "content": question},
        ],
    )
    return response.choices[0].message.content.strip()
```

**Example:**

```
Specific: "What is the late fee for the Pro plan after 30 days?"
Step-back: "What are the billing and payment terms for subscription plans?"
```

Retrieve for both, merge, then answer from the combined context.

---

## Choosing the Right Technique

| Technique | Best for | Extra LLM calls | Latency impact |
|-----------|----------|----------------|----------------|
| Standalone rewrite | Multi-turn conversations | 1 | Low |
| Vocabulary rewrite | Domain-specific corpora | 1 | Low |
| HyDE | Factual Q&A, precise answers | 1 | Medium |
| Multi-query | Broad topic coverage, complex questions | 1 (batch) | Medium |
| Step-back | Deep / conceptual questions | 1 | Medium |

For most production RAG systems, **standalone rewriting** (to fix conversational references) and **HyDE or multi-query** (to improve retrieval quality) together cover the majority of cases.

---

## Full Query Enhancement Pipeline

```python
def enhanced_retrieval(
    session,
    history: list[dict],
    question: str,
    top_k: int = 5,
) -> list[DocumentChunk]:

    # Step 1: Rewrite to standalone if there's conversation history
    if history:
        question = rewrite_as_standalone(history, question)

    # Step 2: Multi-query expansion + retrieval + merge
    candidates = multi_query_retrieve(session, question, top_k=top_k * 4)

    # Step 3: Rerank
    return rerank(question, candidates, top_k=top_k)
```

---

## Further Reading

- [LangChain — Multi-query retriever](https://python.langchain.com/docs/how_to/MultiQueryRetriever/)
- [HyDE paper (Gao et al., 2022)](https://arxiv.org/abs/2212.10496)
- [Step-back prompting (DeepMind)](https://arxiv.org/abs/2310.06117)
- [LlamaIndex — Query transformations](https://docs.llamaindex.ai/en/stable/module_guides/querying/query_transform/)
