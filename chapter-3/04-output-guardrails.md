# Output Guardrails: Groundedness, Relevance, and Format Control

Output guardrails validate the LLM's response **before it is returned to the user**. They act as a quality gate that catches hallucinations, evasive answers, and malformed outputs — converting a probabilistic model's output into something the rest of your system can depend on.

---

## The Output Guardrail Pipeline

```
LLM response (raw)
      │
      ▼
[1] Format validation       ← is the JSON/markdown structure correct?
      │
      ▼
[2] Groundedness check      ← does the answer stay within the retrieved context?
      │
      ▼
[3] Relevance check         ← does the answer actually address the question?
      │
      ▼
Validated response  →  client
```

Any failed check should trigger a retry, a fallback message, or a flag for human review — depending on the severity and system requirements.

---

## 1. Format Control

The cheapest and fastest guardrail. Validate structure before anything else — there's no point running expensive LLM-based checks on a malformed response.

### Pydantic / Zod structural validation

Using OpenAI's Structured Outputs (covered in Chapter 1) makes format violations nearly impossible at the generation level. For cases where you can't use Structured Outputs, validate the parsed output against your schema:

```python
from pydantic import BaseModel, ValidationError
import json

class RAGResponse(BaseModel):
    answer: str
    source_ids: list[str]
    abstained: bool

def validate_format(raw: str) -> RAGResponse:
    try:
        data = json.loads(raw)
        return RAGResponse(**data)
    except (json.JSONDecodeError, ValidationError) as e:
        raise ValueError(f"Format validation failed: {e}")
```

### Markdown structure enforcement

When the expected output is markdown (e.g. a formatted report), validate that required sections exist:

```python
import re

REQUIRED_SECTIONS = ["## Summary", "## Details", "## Sources"]

def validate_markdown_structure(text: str) -> bool:
    return all(section in text for section in REQUIRED_SECTIONS)
```

### Format guardrail with retry

```python
def generate_with_format_retry(messages: list[dict], schema: type[BaseModel], max_attempts: int = 3) -> BaseModel:
    for attempt in range(max_attempts):
        response = client.beta.chat.completions.parse(
            model="gpt-4o",
            temperature=0.0,
            messages=messages,
            response_format=schema,
        )
        result = response.choices[0].message.parsed
        if result is not None:
            return result
        # If parse returned None (refusal), retry
        if attempt < max_attempts - 1:
            messages = messages + [{"role": "user", "content": "Please provide a valid response in the required format."}]
    raise RuntimeError("Could not obtain a valid formatted response.")
```

---

## 2. Groundedness / Faithfulness

A **grounded** response contains only information that can be traced to the retrieved context. **Faithfulness** is its inverse check: the response does not contradict the retrieved context.

Both are measured by asking a judge (LLM or specialized model) to verify each claim in the answer against the source documents.

### LLM-as-judge groundedness check

```python
from pydantic import BaseModel

class GroundednessResult(BaseModel):
    is_grounded: bool
    ungrounded_claims: list[str]   # claims not supported by context
    score: float                   # 0.0 (fully hallucinated) to 1.0 (fully grounded)

GROUNDEDNESS_PROMPT = """
You are a fact-checking assistant. You will be given:
1. A set of source documents (CONTEXT)
2. A generated answer (ANSWER)

Your task: identify any claims in the ANSWER that are NOT supported by the CONTEXT.
A claim is "ungrounded" if it cannot be directly inferred from the provided documents.

Return JSON with:
- is_grounded: true if ALL claims are supported, false otherwise
- ungrounded_claims: list of specific unsupported statements (empty list if fully grounded)
- score: float between 0 and 1 (proportion of claims that ARE grounded)
"""

def check_groundedness(answer: str, context_chunks: list[DocumentChunk]) -> GroundednessResult:
    context_text = "\n\n".join(
        f"[{chunk.doc_id}]: {chunk.content}" for chunk in context_chunks
    )

    response = client.beta.chat.completions.parse(
        model="gpt-4o",
        temperature=0.0,
        messages=[
            {"role": "system", "content": GROUNDEDNESS_PROMPT},
            {"role": "user",   "content": f"<context>\n{context_text}\n</context>\n\n<answer>\n{answer}\n</answer>"},
        ],
        response_format=GroundednessResult,
    )
    return response.choices[0].message.parsed
```

### Groundedness with Guardrails AI

[Guardrails AI](https://www.guardrailsai.com/) provides ready-made validators including `GroundednessChecker`:

```python
from guardrails import Guard
from guardrails.hub import GroundednessChecker

guard = Guard().use(
    GroundednessChecker(
        sources=retrieved_chunks_text,
        on_fail="reask",   # "reask" | "fix" | "exception" | "filter"
    )
)

result = guard(
    llm_api=client.chat.completions.create,
    model="gpt-4o",
    messages=[...],
)
validated_output = result.validated_output
```

### Handling groundedness failures

```python
GROUNDEDNESS_MIN_SCORE = 0.8

def grounded_answer(answer: str, chunks: list[DocumentChunk]) -> str:
    result = check_groundedness(answer, chunks)

    if result.score < GROUNDEDNESS_MIN_SCORE:
        # Option A: Retry with explicit constraint
        return regenerate_grounded(chunks, question, ungrounded=result.ungrounded_claims)

    if not result.is_grounded:
        # Option B: Return abstention (safer for high-stakes domains)
        return ABSTENTION_MESSAGE

    return answer
```

---

## 3. Response Relevance

A response can be grounded (sourced from documents) yet still **not answer the question** — the model deflects, answers a related question, or provides generic information.

### LLM-as-judge relevance check

```python
class RelevanceResult(BaseModel):
    is_relevant: bool
    score: float       # 0.0 (completely off-topic) to 1.0 (directly answers the question)
    reason: str

RELEVANCE_PROMPT = """
You are a relevance evaluator. Given a user question and a generated answer,
determine whether the answer actually addresses and answers the question asked.

Score 1.0: The answer directly and completely addresses the question.
Score 0.5: The answer partially addresses the question or addresses a related but different question.
Score 0.0: The answer is off-topic or evades the question entirely.

Return JSON: is_relevant (bool), score (float), reason (string).
"""

def check_relevance(question: str, answer: str) -> RelevanceResult:
    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[
            {"role": "system", "content": RELEVANCE_PROMPT},
            {"role": "user",   "content": f"Question: {question}\n\nAnswer: {answer}"},
        ],
        response_format=RelevanceResult,
    )
    return response.choices[0].message.parsed
```

### Common irrelevance patterns

| Pattern | Example |
|---------|---------|
| Generic non-answer | "That's a great question. Please check our website for more details." |
| Wrong question answered | Asked about refund deadline; answered about refund eligibility instead |
| Excessive hedge | "It's hard to say without more information. Generally speaking..." |
| Partial answer + deflection | Answers part of the question then redirects to human support |

---

## 4. Composing Output Guardrails

```python
from dataclasses import dataclass

@dataclass
class OutputGuardrailResult:
    passed: bool
    validated_answer: str
    guardrails_status: dict   # {"groundedness": 0.95, "relevance": 0.9, "format": True}
    triggered_rules: list[str]

def run_output_guardrails(
    answer: str,
    question: str,
    chunks: list[DocumentChunk],
) -> OutputGuardrailResult:
    triggered = []
    status = {}

    # 1. Format — fastest, cheapest
    try:
        # If you used Structured Outputs, this is already guaranteed.
        # Otherwise validate schema here.
        status["format"] = True
    except ValueError:
        return OutputGuardrailResult(
            passed=False,
            validated_answer=ABSTENTION_MESSAGE,
            guardrails_status={"format": False},
            triggered_rules=["format_violation"],
        )

    # 2. Groundedness
    gnd = check_groundedness(answer, chunks)
    status["groundedness"] = gnd.score
    if not gnd.is_grounded:
        triggered.append("ungrounded_claims")
        if gnd.score < 0.5:
            return OutputGuardrailResult(
                passed=False,
                validated_answer=ABSTENTION_MESSAGE,
                guardrails_status=status,
                triggered_rules=triggered,
            )

    # 3. Relevance
    rel = check_relevance(question, answer)
    status["relevance"] = rel.score
    if not rel.is_relevant:
        triggered.append("irrelevant_answer")

    passed = len(triggered) == 0
    return OutputGuardrailResult(
        passed=passed,
        validated_answer=answer if passed else ABSTENTION_MESSAGE,
        guardrails_status=status,
        triggered_rules=triggered,
    )
```

---

## NeMo Guardrails (Reference)

[NVIDIA NeMo Guardrails](https://docs.nvidia.com/deeplearning/nemo/guardrails/index.html) is a framework that uses a declarative language (Colang) to define dialog flows and guardrail policies. It's particularly suited for conversational AI where complex policy enforcement is needed.

```colang
define user ask off topic
  "Tell me about the weather"
  "Who won the game last night?"

define bot refuse off topic
  "I can only answer questions about our products and services."

define flow
  user ask off topic
  bot refuse off topic
```

---

## Guardrail Cost and Latency Budget

Each LLM-based guardrail check adds latency and cost. Plan your budget:

| Check | Model | Latency | Cost |
|-------|-------|---------|------|
| Format (Pydantic) | None | < 1ms | Free |
| Groundedness | gpt-4o | +500–1500ms | ~$0.002 |
| Relevance | gpt-4o-mini | +200–600ms | ~$0.0002 |
| Topic filter (input) | gpt-4o-mini | +200–600ms | ~$0.0002 |

**Optimization strategies:**
- Run groundedness and relevance checks in parallel with `asyncio.gather`.
- Use smaller models (gpt-4o-mini) for relevance; reserve gpt-4o for groundedness.
- Cache guardrail results for identical (query, answer) pairs.
- Only run expensive guardrails in `debug_mode` for internal testing; run lightweight ones in production.

---

## Further Reading

- [Guardrails AI documentation](https://www.guardrailsai.com/docs)
- [NeMo Guardrails](https://docs.nvidia.com/deeplearning/nemo/guardrails/index.html)
- [RAGAS — Faithfulness metric](https://docs.ragas.io/en/latest/concepts/metrics/faithfulness.html)
- [RAGAS — Answer relevancy](https://docs.ragas.io/en/latest/concepts/metrics/answer_relevance.html)
