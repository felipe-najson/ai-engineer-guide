# Grounding: Citations, Minimum Evidence, and the Abstention Policy

Grounding is the set of mechanisms that ensure an LLM's answer is anchored to the retrieved documents — not to its training data, not to speculation, and not to thin air. A grounded RAG system can prove every claim it makes by pointing to a source.

---

## What is Grounding?

A response is **grounded** when every factual claim it makes can be traced to a specific piece of retrieved evidence. The opposite — an answer based on the model's training data or creative inference — is called a **hallucination**.

```
Grounded answer:
  "Refunds are processed within 5–7 business days [doc_043]."
  ↑ directly supported by retrieved text

Hallucinated answer:
  "Refunds typically take 3–10 business days depending on your bank."
  ↑ plausible, sounds reasonable, but not from any retrieved document
```

---

## The Three Grounding Mechanisms

### 1. Prompt-level grounding

Instructing the model via the system prompt to only use provided context (covered in `06-prompting-for-rag.md`). This is necessary but not sufficient on its own.

```python
SYSTEM_PROMPT = """
Answer ONLY using the information in the <context> section.
Do not use prior knowledge.
If the context does not contain the answer, say: "I don't have enough information."
"""
```

### 2. Citations

Requiring the model to reference the specific document(s) it used, in the structured output. Citations serve two purposes:
- **User trust**: the user can verify the answer by reading the source.
- **Debugging**: when an answer is wrong, you can trace which chunk was the culprit.

```python
class RAGResponse(BaseModel):
    answer: str
    source_ids: list[str]   # IDs of chunks actually used
    abstained: bool
```

### 3. Abstention policy

An explicit rule that forces the model to say "I don't know" rather than invent an answer when retrieved context is insufficient. This is a hard, verifiable contract — not a best-effort behavior.

---

## Minimum Evidence Policy

Before calling the LLM, enforce a minimum evidence threshold programmatically. The model should never be asked to answer from zero context.

```python
MIN_CHUNKS_REQUIRED = 1
SIMILARITY_THRESHOLD = 0.65

def retrieve_or_abstain(session, client, question: str) -> RAGResponse:
    query_embedding = embed(question)
    chunks = retrieve_with_threshold(session, query_embedding, threshold=SIMILARITY_THRESHOLD)

    # Programmatic abstention — no LLM call needed
    if len(chunks) < MIN_CHUNKS_REQUIRED:
        return RAGResponse(
            answer="I don't have enough information to answer this question.",
            source_ids=[],
            abstained=True,
        )

    return call_llm_for_answer(chunks, question)
```

Triggering abstention before the LLM call:
- Saves tokens and cost.
- Produces a deterministic, testable outcome.
- Prevents the model from "trying its best" with zero evidence.

---

## Abstention Policy Design

### The abstention string must be exact and constant

Define one canonical abstention string and use it everywhere — in the system prompt, in the response schema default, and in tests.

```python
ABSTENTION_MESSAGE = "I don't have enough information to answer this question."

SYSTEM_PROMPT = f"""
...
If the context is insufficient, respond with exactly:
"{ABSTENTION_MESSAGE}"
Do not modify or paraphrase this message.
"""
```

### Test it explicitly in your golden set

Your evaluation suite (Chapter 3) must include questions that are **intentionally out of scope** — questions whose answer does not exist in your document corpus. Every one of these should produce `abstained=True`.

```python
# Golden set entries for abstention testing
out_of_scope_questions = [
    "What is the weather in New York today?",
    "Who is the CEO of Apple?",
    "Explain quantum entanglement.",
]

for q in out_of_scope_questions:
    response = answer_question(session, client, q)
    assert response.abstained is True, f"Should have abstained for: {q}"
    assert response.answer == ABSTENTION_MESSAGE
```

---

## Citation Validation

After getting the model's response, verify that the cited document IDs actually exist in the retrieved chunks — not invented ones.

```python
def validate_citations(response: RAGResponse, retrieved_chunks: list[DocumentChunk]) -> RAGResponse:
    retrieved_ids = {chunk.doc_id for chunk in retrieved_chunks}
    valid_ids = [sid for sid in response.source_ids if sid in retrieved_ids]

    if len(valid_ids) < len(response.source_ids):
        hallucinated = set(response.source_ids) - retrieved_ids
        logger.warning(
            "Model cited non-existent document IDs",
            extra={"hallucinated_ids": list(hallucinated)},
        )

    return RAGResponse(
        answer=response.answer,
        source_ids=valid_ids,  # only return validated citations
        abstained=response.abstained,
    )
```

---

## Grounding Checklist

The full grounding stack for a production RAG system:

```python
def grounded_rag(session, client, question: str, collection_name: str) -> RAGResponse:
    # 1. Retrieve with similarity threshold
    query_embedding = embed(question)
    chunks = retrieve_with_threshold(session, query_embedding, threshold=0.65)

    # 2. Programmatic abstention (before LLM call)
    if not chunks:
        return RAGResponse(
            answer=ABSTENTION_MESSAGE,
            source_ids=[],
            abstained=True,
        )

    # 3. Build grounded prompt (delimited context + citation requirement)
    user_message = build_user_message(chunks, question)

    # 4. LLM call with structured output (enforces citation field)
    response = client.beta.chat.completions.parse(
        model="gpt-4o",
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        response_format=RAGResponse,
    )
    result = response.choices[0].message.parsed

    # 5. Validate cited IDs are real
    result = validate_citations(result, chunks)

    # 6. Detect LLM-level abstention (model decided context was insufficient)
    if result.answer.strip() == ABSTENTION_MESSAGE:
        result = RAGResponse(
            answer=ABSTENTION_MESSAGE,
            source_ids=[],
            abstained=True,
        )

    return result
```

---

## Why Low Thresholds Induce Hallucinations

A similarity threshold that is too low allows marginally relevant (or entirely irrelevant) chunks into the context. The model then faces a choice: abstain (correct) or reason from the noise (often wrong).

```
Query:  "What is the late fee for overdue payments?"

With threshold=0.30 (too low), top results might be:
  similarity=0.42 → "We accept Visa, Mastercard, and PayPal."    ← about payments, not late fees
  similarity=0.38 → "Your invoice is due on the 1st of the month." ← adjacent topic

The model sees "payment" mentions and invents: "The late fee is 1.5% per month."
```

With `threshold=0.65`, neither chunk passes — the system abstains correctly.

**Rule:** when in doubt, a threshold that's too high (more abstentions) is safer than one that's too low (more hallucinations).

---

## Grounding vs Faithfulness vs Relevance

These terms are used in evaluation frameworks (Chapter 3) and are worth distinguishing:

| Concept | Definition | What fails |
|---------|-----------|-----------|
| **Grounding** | Answer is supported by retrieved context | Model uses training data or invents facts |
| **Faithfulness** | Answer does not contradict the retrieved context | Answer says the opposite of what the document says |
| **Relevance** | Answer addresses the user's actual question | Answer talks about a related but different topic |
| **Citation accuracy** | Cited sources actually contain the claimed information | Model cites a real doc that doesn't support the claim |

A response can be faithful (doesn't contradict context) but not relevant (answers a different question). The full evaluation suite in Chapter 3 measures all four.

---

## Further Reading

- [RAGAS — RAG evaluation framework](https://docs.ragas.io/)
- [Guardrails AI — Groundedness validator](https://www.guardrailsai.com/docs)
- [Anthropic — Reducing hallucinations](https://docs.anthropic.com/en/docs/test-and-evaluate/strengthen-guardrails/reduce-hallucinations)
- [LlamaIndex — Faithfulness evaluator](https://docs.llamaindex.ai/en/stable/module_guides/evaluating/usage_pattern/)
