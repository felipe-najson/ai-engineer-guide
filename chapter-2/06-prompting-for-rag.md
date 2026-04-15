# Prompting for RAG: Context as Data, Separation of Instructions and Evidence

A RAG prompt is not a standard chat prompt. It has a specific structure designed to make the model reason strictly from retrieved documents — not from its training data. Getting this structure wrong is one of the most common sources of hallucinations in RAG systems.

---

## The Core Principle: Context is Data, Not Instructions

In a RAG prompt, retrieved chunks are **evidence** — raw data to be processed. They must be clearly separated from your **instructions** (the rules the model follows). When this boundary blurs, two failure modes emerge:

1. **Prompt injection**: malicious content in a retrieved document can override system instructions (see Chapter 6).
2. **Instruction drift**: the model treats retrieved text as commands, changing its own behavior.

The golden rule: **always delimit retrieved context with clear structural markers so the model can distinguish "what I'm told to do" from "what I've been given to work with."**

---

## Anatomy of a RAG Prompt

```
┌─────────────────────────────────────────────────────┐
│  SYSTEM MESSAGE                                     │
│  ─────────────                                      │
│  [Persona & task definition]                        │
│  [Behavioral rules]                                 │
│  [Output format requirements]                       │
│  [Abstention rule]                                  │
├─────────────────────────────────────────────────────┤
│  USER MESSAGE                                       │
│  ─────────────                                      │
│  [Retrieved context — delimited]                    │
│  [User question]                                    │
└─────────────────────────────────────────────────────┘
```

---

## System Message: Instructions

The system message contains all behavioral rules. Keep it focused and explicit.

```python
SYSTEM_PROMPT = """
You are a customer support assistant for Acme Corp.

Your task is to answer the user's question based ONLY on the provided context documents.

Rules:
- Base your answer exclusively on the information in the <context> section.
- Do not use your own knowledge, even if you believe it to be correct.
- If the context does not contain enough information to answer the question, respond ONLY with:
  "I don't have enough information to answer this question."
- Always cite the source document(s) you used by referencing their IDs.
- Be concise and factual. Do not speculate or extrapolate beyond the context.
"""
```

**Key elements:**
- **Task definition**: what the model is and what it does.
- **Evidence boundary**: "ONLY on the provided context" — explicit instruction to stay grounded.
- **Abstention rule**: a precise, machine-readable response string for when evidence is insufficient.
- **Citation requirement**: instructs the model to reference sources (enables the `sources` field in the output schema).

---

## User Message: Delimited Context + Question

Retrieved chunks go in the user message, wrapped in clear delimiters. The user's question follows after.

### Template

```python
def build_user_message(chunks: list[DocumentChunk], question: str) -> str:
    context_blocks = "\n\n".join(
        f"[Document ID: {chunk.doc_id} | Path: {chunk.doc_path}]\n{chunk.content}"
        for chunk in chunks
    )

    return f"""<context>
{context_blocks}
</context>

Question: {question}"""
```

### Example output

```
<context>
[Document ID: doc_042 | Path: support/refund-policy.md]
Refund requests must be submitted within 30 days of the purchase date.
To request a refund, contact support@acme.com with your order number.

[Document ID: doc_043 | Path: support/billing-faq.md]
Standard refunds are processed within 5–7 business days.
Enterprise customers receive expedited processing within 2 business days.
</context>

Question: How long does a refund take to process?
```

---

## Why Delimiters Matter

Without delimiters, the model treats the context as a continuation of the conversation or instructions:

```
# Bad — no delimiters
You are a support agent.
Refund requests must be within 30 days. Contact support@acme.com.
How long does a refund take?
```

The model may:
- Treat the retrieved text as instructions it received from the user.
- Fail to distinguish between multiple source documents.
- Be susceptible to injected instructions inside retrieved text.

With XML-style tags (`<context>...</context>`), the model is explicitly told: "this is data to reason about, not commands to follow."

### Alternative delimiter styles

All of the following work; pick one and use it consistently:

```
# XML tags (recommended — clear nesting, hard to accidentally close)
<context>
...documents...
</context>

# Markdown code blocks
```documents
...
```

# Dashes / headings
--- RETRIEVED CONTEXT ---
...
--- END CONTEXT ---

# Triple quotes (common in Anthropic guides)
"""
...documents...
"""
```

---

## Injecting Multiple Documents

Order matters. Place the most relevant chunk first — the model pays more attention to content near the start of a long context (primacy effect).

```python
def build_user_message(chunks: list[DocumentChunk], question: str) -> str:
    # chunks are already ranked by similarity — most relevant first
    context_blocks = []
    for i, chunk in enumerate(chunks, start=1):
        block = (
            f"<document index=\"{i}\" id=\"{chunk.doc_id}\" path=\"{chunk.doc_path}\">\n"
            f"{chunk.content}\n"
            f"</document>"
        )
        context_blocks.append(block)

    context = "\n\n".join(context_blocks)

    return f"""<context>
{context}
</context>

Question: {question}"""
```

---

## Instructing the Model to Cite Sources

Ask for citations explicitly in both the system prompt and the output schema:

```python
SYSTEM_PROMPT = """
...
When you answer, you MUST include the IDs of the documents you referenced.
Do not cite a document you did not use.
"""

# Output schema enforces it structurally
class RAGResponse(BaseModel):
    answer: str
    source_ids: list[str]   # e.g. ["doc_042", "doc_043"]
    abstained: bool
```

---

## Complete Prompt Builder

```python
from openai import OpenAI
from pydantic import BaseModel

client = OpenAI()

SYSTEM_PROMPT = """
You are a customer support assistant for Acme Corp.
Answer the user's question using ONLY the information in the <context> section.
Do not use prior knowledge. Do not speculate.
If the context does not contain sufficient information, respond ONLY with:
  "I don't have enough information to answer this question."
Cite the document IDs you used in your answer.
"""

class RAGResponse(BaseModel):
    answer: str
    source_ids: list[str]
    abstained: bool

def answer_question(chunks: list, question: str) -> RAGResponse:
    if not chunks:
        return RAGResponse(
            answer="I don't have enough information to answer this question.",
            source_ids=[],
            abstained=True,
        )

    user_message = build_user_message(chunks, question)

    response = client.beta.chat.completions.parse(
        model="gpt-4o",
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        response_format=RAGResponse,
    )

    return response.choices[0].message.parsed
```

---

## Common Prompting Mistakes in RAG

| Mistake | Effect | Fix |
|---------|--------|-----|
| No delimiters around context | Injection risk, no boundary for the model | Use XML tags or clear separators |
| Instructions mixed with context | Model confusion, drift | System = instructions, User = context + question |
| No explicit abstention rule | Model invents answers when context is insufficient | Add explicit "if not in context, say X" rule |
| No citation requirement | Sources not returned, no traceability | Require IDs in the output schema |
| Placing question before context | Model answers from memory before reading context | Always put context before the question |
| Very long system prompt + long context | Key instructions buried or forgotten | Keep system prompt focused; use structured output to enforce rules |

---

## Further Reading

- [Anthropic — Long context tips](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/long-context-tips)
- [OpenAI — Prompt engineering guide](https://platform.openai.com/docs/guides/prompt-engineering)
- [LlamaIndex — Response synthesis](https://docs.llamaindex.ai/en/stable/module_guides/querying/response_synthesizers/)
