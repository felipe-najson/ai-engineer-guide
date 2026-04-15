# Structured Outputs / JSON Mode: Guarantees and Common Failures

Getting an LLM to return valid, schema-conformant JSON is one of the most critical skills in production AI engineering. This document covers the available mechanisms, their real guarantees, and the failure modes you must defend against.

---

## Why Structured Outputs Matter

LLMs produce free-form text by default. For an application to use that output programmatically (route a request, update a database, trigger a workflow), the output must be predictable and machine-readable. Structured output is what bridges probabilistic generation and deterministic systems.

---

## The Three Mechanisms (in order of reliability)

### 1. Prompt-only (weakest)

Ask the model to return JSON in the prompt. No technical enforcement.

```python
messages = [
    {"role": "system", "content": "Always reply with a JSON object with fields: category, confidence."},
    {"role": "user",   "content": "Classify: 'My order is late'"},
]
```

**What you actually get:** JSON most of the time, but with no guarantee. The model may:
- Add prose before or after the JSON block.
- Return `undefined` or `null` for required fields.
- Use different key names than specified.
- Return invalid JSON when uncertain.

**Use only for:** prototyping or when neither of the options below is available.

---

### 2. JSON Mode

Most providers expose a `response_format` parameter that constrains the model to output valid JSON syntax, but **does not enforce any specific schema**.

```python
response = client.chat.completions.create(
    model="gpt-4o",
    response_format={"type": "json_object"},
    messages=[
        {"role": "system", "content": "Return a JSON with: category (string), confidence (float 0-1)."},
        {"role": "user",   "content": "Classify: 'My order is late'"},
    ],
)
```

**Real guarantees:**
- Output will be parseable by `json.loads()`. No syntax errors.
- Field names and types are still up to the model — not guaranteed.

**Common failures:**
- Returns `{"category": "complaint", "confidence": "high"}` — `confidence` is a string, not a float.
- Adds extra fields not in your schema.
- Returns an empty object `{}` when the model is uncertain.
- Nested objects may have missing required fields.

---

### 3. Structured Outputs / Schema-constrained generation (strongest)

OpenAI (and others) support passing a full JSON Schema. The model's output is constrained via **logit biasing at generation time** — tokens that would violate the schema are suppressed.

```python
from pydantic import BaseModel

class ClassificationResult(BaseModel):
    category: str
    confidence: float
    reasoning: str

response = client.beta.chat.completions.parse(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "Classify the support ticket."},
        {"role": "user",   "content": "My order is late."},
    ],
    response_format=ClassificationResult,
)

result: ClassificationResult = response.choices[0].message.parsed
```

**Real guarantees:**
- Output will always match the schema structure (required fields present, correct types).
- Pydantic validators run automatically when using `.parse()`.

**Limitations:**
- Not all providers support it (check availability before relying on it).
- Schema complexity is limited (no recursive schemas, limited union types on some providers).
- Does **not** guarantee semantic correctness — the model can return `confidence=0.97` for a wrong answer.

---

## Comparison Table

| Mechanism | Syntax valid? | Schema enforced? | Field types guaranteed? | Provider support |
|-----------|--------------|-----------------|------------------------|-----------------|
| Prompt-only | ✗ | ✗ | ✗ | Universal |
| JSON Mode | ✓ | ✗ | ✗ | Most major providers |
| Structured Outputs | ✓ | ✓ | ✓ | OpenAI, some others |

---

## Common Failure Modes

Even with JSON Mode or Structured Outputs, certain failures can occur:

### Semantic failures (all mechanisms)
- **Hallucinated categories**: The model returns a value not in your allowed enum.
- **Wrong confidence calibration**: `confidence=0.99` on an obviously uncertain classification.
- **Reasoning mismatch**: The `reasoning` field contradicts the `category`.

### Structural failures (JSON Mode and prompt-only)
- `confidence` returned as `"0.8"` (string) instead of `0.8` (float).
- Missing required fields: `{}` or `{"category": "billing"}` with no `confidence`.
- Truncated JSON when output is very long and hits a token limit.

### Encoding/parsing failures
- Control characters inside strings that break JSON parsers.
- Unicode escape issues in non-English responses.
- Trailing commas (invalid JSON, but GPT occasionally produces them at low temperature).

---

## Defense Strategy

```python
import json
from pydantic import BaseModel, ValidationError
from openai import OpenAI

client = OpenAI()

class ClassificationResult(BaseModel):
    category: str
    confidence: float
    reasoning: str

def classify_with_fallback(text: str, categories: list[str]) -> ClassificationResult:
    system_prompt = (
        f"Classify the text into one of: {categories}. "
        "Respond with JSON: category (string), confidence (float 0-1), reasoning (string)."
    )

    for attempt in range(3):
        try:
            response = client.beta.chat.completions.parse(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": text},
                ],
                response_format=ClassificationResult,
            )
            result = response.choices[0].message.parsed

            # Semantic validation: category must be in the allowed list
            if result.category not in categories:
                raise ValueError(f"Category '{result.category}' not in allowed list")

            return result

        except (ValidationError, ValueError) as e:
            if attempt == 2:
                raise RuntimeError(f"Failed to get valid classification after 3 attempts: {e}")
            # retry on next iteration
```

---

## Production Checklist

- [ ] Use Structured Outputs (schema-constrained) when available; fall back to JSON Mode.
- [ ] Always validate with Pydantic/Zod — never trust raw LLM output in application logic.
- [ ] Add semantic validation on top of structural validation (enums, value ranges).
- [ ] Implement retry logic for validation failures (see `06-error-recovery-strategies.md`).
- [ ] Log the raw LLM response alongside your parsed result for debugging.
- [ ] Set `temperature=0` for classification and extraction tasks.

---

## Further Reading

- [OpenAI — Structured Outputs](https://platform.openai.com/docs/guides/structured-outputs)
- [Prompt Engineering Roadmap — Structured Outputs](https://roadmap.sh/prompt-engineering)
- [Pydantic docs](https://docs.pydantic.dev/)
- [Zod docs (TypeScript)](https://zod.dev/)
