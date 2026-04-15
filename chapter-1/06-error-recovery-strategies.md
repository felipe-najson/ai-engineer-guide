# Error Recovery Strategies: Invalid JSON, Missing Fields, Incorrect Types

LLM outputs will fail validation. Not often — but often enough that production systems must have explicit recovery paths. This document covers the error taxonomy and the strategies to handle each case.

---

## The Error Taxonomy

When parsing LLM output, failures fall into three distinct layers:

```
LLM response (raw string)
        │
        ▼
  [1] JSON parsing       ← SyntaxError / json.JSONDecodeError
        │
        ▼
  [2] Schema validation  ← Pydantic ValidationError / ZodError
        │
        ▼
  [3] Semantic validation ← Custom business logic failures
        │
        ▼
  Valid, trusted output
```

Each layer requires a different recovery strategy.

---

## Layer 1: Invalid JSON

The model returned something that is not parseable JSON at all.

### Common causes

- Model "talked around" the JSON: `"Sure! Here's the result: {"category": "billing"}"`
- Truncated output due to hitting the `max_tokens` limit mid-JSON.
- Model returned markdown: ` ```json\n{"category": "billing"}\n``` `
- Empty response.

### Recovery strategies

#### A) Extract JSON from noisy output

````python
import re
import json

def extract_json(text: str) -> dict:
    # Strip markdown code fences
    text = re.sub(r"```(?:json)?\s*", "", text).strip()

    # Find the first complete JSON object or array
    match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in LLM output: {repr(text)}")

    return json.loads(match.group(1))
````

#### B) Retry with a stricter prompt

```python
STRICT_PROMPT_ADDON = (
    "\n\nIMPORTANT: Your response must be ONLY a JSON object. "
    "No prose, no markdown, no code fences. Start your response with '{' and end with '}'."
)

def parse_with_retry(text: str, schema: type[BaseModel], client, messages: list) -> BaseModel:
    for attempt in range(3):
        try:
            raw = extract_json(text)
            return schema(**raw)
        except (ValueError, json.JSONDecodeError):
            if attempt == 2:
                raise
            # Add stricter instruction and retry
            messages[-1]["content"] += STRICT_PROMPT_ADDON
            text = call_llm(client, messages)
```

#### C) Increase `max_tokens` budget

Truncated JSON is a common root cause. Always set `max_tokens` generously for responses that include JSON.

```python
response = client.chat.completions.create(
    model="gpt-4o",
    max_tokens=1024,  # never leave this at default for structured outputs
    messages=[...],
)
```

---

## Layer 2: Schema Validation Failures

The JSON is valid but doesn't match the expected schema.

### Missing required fields

**Example:** Model returns `{"category": "billing"}` — no `confidence` or `reasoning`.

**Strategy:** Retry with field-specific feedback.

```python
from pydantic import ValidationError

def classify_with_feedback(text: str, client, messages: list) -> ClassificationResult:
    for attempt in range(3):
        raw_text = call_llm(client, messages)
        try:
            data = json.loads(raw_text)
            return ClassificationResult(**data)
        except ValidationError as e:
            missing = [err["loc"][0] for err in e.errors() if err["type"] == "missing"]
            if missing and attempt < 2:
                # Feed the error back to the model
                messages.append({
                    "role": "user",
                    "content": f"Your response was missing required fields: {missing}. "
                               "Please provide the complete JSON including all required fields."
                })
            else:
                raise
```

### Incorrect types

**Example:** `confidence` returned as `"high"` (string) instead of `0.9` (float).

**Pydantic handles many coercions automatically:** `"0.9"` → `0.9`. But semantic strings like `"high"` cannot be coerced.

**Strategy:** Use enums to constrain ambiguous fields; add type hints in the prompt.

```python
# In your prompt, be explicit about types
SYSTEM_PROMPT = """
Return a JSON object with exactly these fields:
- category (string): one of "billing", "shipping", "returns", "other"
- confidence (number): a float between 0.0 and 1.0, NOT a word like "high"
- reasoning (string): 1-2 sentences
"""
```

### Values outside allowed ranges

**Example:** `confidence=1.5` (outside `[0,1]`).

**Strategy:** Clamp in a fallback, or retry.

```python
from pydantic import BaseModel, field_validator

class ClassificationResult(BaseModel):
    category: str
    confidence: float
    reasoning: str

    @field_validator("confidence", mode="before")
    @classmethod
    def clamp_confidence(cls, v) -> float:
        # Coerce and clamp rather than reject — less strict but more resilient
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.5  # safe default
        return max(0.0, min(1.0, v))
```

---

## Layer 3: Semantic Validation Failures

The output is structurally valid but semantically wrong.

### Category not in allowed list

```python
def validate_category(result: ClassificationResult, allowed: list[str]) -> None:
    if result.category not in allowed:
        raise ValueError(
            f"Model returned category '{result.category}' which is not in: {allowed}"
        )
```

### Contradiction between fields

```python
def validate_coherence(result: ClassificationResult) -> None:
    if result.confidence > 0.9 and len(result.reasoning) < 20:
        raise ValueError("High confidence claim lacks sufficient reasoning")
```

---

## The Complete Recovery Pattern

```python
import json
import time
from pydantic import BaseModel, ValidationError

def call_llm_with_recovery(
    client,
    messages: list[dict],
    schema: type[BaseModel],
    allowed_categories: list[str] | None = None,
    max_attempts: int = 3,
) -> BaseModel:

    last_error: Exception | None = None

    for attempt in range(max_attempts):
        try:
            response = client.chat.completions.create(
                model="gpt-4o",
                temperature=0.0,
                max_tokens=512,
                messages=messages,
            )
            raw = response.choices[0].message.content

            # Layer 1: JSON parsing
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                data = extract_json(raw)  # try to salvage

            # Layer 2: Schema validation
            result = schema(**data)

            # Layer 3: Semantic validation
            if allowed_categories and hasattr(result, "category"):
                if result.category not in allowed_categories:
                    raise ValueError(f"Invalid category: {result.category}")

            return result

        except (json.JSONDecodeError, ValidationError, ValueError) as e:
            last_error = e
            if attempt < max_attempts - 1:
                # Append error feedback and retry
                messages = messages + [{
                    "role": "user",
                    "content": f"Your previous response had an error: {e}. Please try again.",
                }]
                time.sleep(0.5 * (attempt + 1))  # small delay between retries

    raise RuntimeError(f"Failed after {max_attempts} attempts. Last error: {last_error}")
```

---

## Decision Matrix

| Error type             | First action                   | Fallback                       |
| ---------------------- | ------------------------------ | ------------------------------ |
| Invalid JSON syntax    | Extract from noise with regex  | Retry with strict prompt       |
| Truncated JSON         | Increase `max_tokens`          | Retry                          |
| Missing fields         | Retry with field feedback      | Return safe default / raise    |
| Wrong type             | Pydantic coercion              | Retry with type hint in prompt |
| Out-of-range value     | Clamp in validator             | Retry                          |
| Invalid enum value     | Retry with enum list in prompt | Map to closest valid value     |
| Semantic contradiction | Retry                          | Flag for human review          |

---

## What to Log on Failure

Always log enough to reproduce the failure:

```python
import logging

logger = logging.getLogger(__name__)

def log_failure(raw_response: str, error: Exception, attempt: int, correlation_id: str):
    logger.error(
        "LLM output validation failed",
        extra={
            "correlation_id": correlation_id,
            "attempt": attempt,
            "error_type": type(error).__name__,
            "error_detail": str(error),
            "raw_response_preview": raw_response[:500],  # don't log full PII-containing responses
        }
    )
```

---

## Modern API's

With modern API's, you can handle Layer 1 and Layer 2 within the API call itself.
API's like OpenAI's and Anthropic's support structured outputs out of the box.

```python
def call_llm_with_recovery(client, messages, schema, allowed_categories=None, max_attempts=3):
    for attempt in range(max_attempts):
        try:
            response = client.beta.chat.completions.parse(
                model="gpt-4o",
                messages=messages,
                response_format=schema,  # handles Layer 1 + Layer 2
            )
            result = response.choices[0].message.parsed
            # Only Layer 3 remains your job
            if allowed_categories and result.category not in allowed_categories:
                raise ValueError(f"Invalid category: {result.category}")
            return result
        except ValueError as e:
            # Only semantic errors reach here now
            ...
```

## Further Reading

- [Pydantic — Validation Errors](https://docs.pydantic.dev/latest/concepts/validation_errors/)
- [Zod — Error handling](https://zod.dev/ERROR_HANDLING)
- [OpenAI — Structured Outputs refusals](https://platform.openai.com/docs/guides/structured-outputs#refusals)

```

```
