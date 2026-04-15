# Modeling and Validation: Pydantic (Python) and Zod (TypeScript)

Validation libraries are the contract layer between your LLM and your application. They turn ambiguous model output into typed, safe data structures that the rest of your system can trust.

---

## Why Validation is Non-Negotiable

An LLM is a probabilistic system. Even with JSON Mode or Structured Outputs, you should treat every response as **untrusted input** — the same way you'd treat user-submitted form data. Validation:

- Catches type mismatches before they propagate into business logic.
- Provides clear error messages when the model misbehaves.
- Creates self-documenting schemas that serve as the contract between prompt and application.
- Enables retry logic: if validation fails, you know exactly what went wrong.

---

## Pydantic (Python)

[Pydantic](https://docs.pydantic.dev/) is the de facto standard for data modeling and validation in Python AI/ML stacks.

### Basic model

```python
from pydantic import BaseModel, Field
from enum import Enum

class SentimentEnum(str, Enum):
    positive = "positive"
    negative = "negative"
    neutral  = "neutral"

class ClassificationResult(BaseModel):
    category: SentimentEnum
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str    = Field(min_length=10)
```

Pydantic will:
- Coerce `"0.8"` (string) to `0.8` (float) automatically.
- Raise `ValidationError` if `confidence` is outside `[0, 1]`.
- Raise `ValidationError` if `category` is not one of the enum values.

### Nested models

```python
from pydantic import BaseModel
from typing import Optional

class SourceDocument(BaseModel):
    id: str
    path: str
    relevance_score: float

class RAGResponse(BaseModel):
    answer: str
    sources: list[SourceDocument]
    abstained: bool = False
    metadata: Optional[dict] = None
```

### Custom validators

```python
from pydantic import BaseModel, field_validator

class ClassificationResult(BaseModel):
    category: str
    confidence: float
    allowed_categories: list[str]

    @field_validator("category")
    @classmethod
    def category_must_be_in_allowed(cls, v: str, info) -> str:
        allowed = info.data.get("allowed_categories", [])
        if allowed and v not in allowed:
            raise ValueError(f"'{v}' is not in the allowed categories: {allowed}")
        return v
```

### Parsing and handling errors

```python
from pydantic import ValidationError
import json

raw_llm_response = '{"category": "billing", "confidence": 1.5, "reasoning": "ok"}'

try:
    data = json.loads(raw_llm_response)
    result = ClassificationResult(**data)
except json.JSONDecodeError as e:
    print(f"LLM returned invalid JSON: {e}")
except ValidationError as e:
    print(f"Schema validation failed:\n{e}")
    # e.errors() returns a structured list of error details
    for error in e.errors():
        print(f"  Field: {error['loc']}, Issue: {error['msg']}")
```

### Integration with OpenAI Structured Outputs

```python
from openai import OpenAI
from pydantic import BaseModel

client = OpenAI()

class TicketClassification(BaseModel):
    category: str
    priority: int  # 1 (low) to 5 (critical)
    summary: str

response = client.beta.chat.completions.parse(
    model="gpt-4o",
    messages=[...],
    response_format=TicketClassification,
)

result: TicketClassification = response.choices[0].message.parsed
# result is already validated — no json.loads() needed
```

---

## Zod (TypeScript)

[Zod](https://zod.dev/) is the TypeScript equivalent. It provides schema declaration, type inference, and runtime validation.

### Basic schema

```typescript
import { z } from "zod";

const SentimentEnum = z.enum(["positive", "negative", "neutral"]);

const ClassificationResultSchema = z.object({
  category:   SentimentEnum,
  confidence: z.number().min(0).max(1),
  reasoning:  z.string().min(10),
});

type ClassificationResult = z.infer<typeof ClassificationResultSchema>;
```

### Parsing LLM output

```typescript
import { z } from "zod";

const ClassificationResultSchema = z.object({
  category:   z.string(),
  confidence: z.number().min(0).max(1),
  reasoning:  z.string(),
});

async function classifyText(text: string): Promise<ClassificationResult> {
  const raw = await callLLM(text); // returns a string

  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    throw new Error(`LLM returned invalid JSON: ${raw}`);
  }

  const result = ClassificationResultSchema.safeParse(parsed);
  if (!result.success) {
    throw new Error(`Validation failed: ${result.error.message}`);
  }

  return result.data;
}
```

### Nested schemas and optional fields

```typescript
const SourceDocumentSchema = z.object({
  id:               z.string(),
  path:             z.string(),
  relevance_score:  z.number(),
});

const RAGResponseSchema = z.object({
  answer:     z.string(),
  sources:    z.array(SourceDocumentSchema),
  abstained:  z.boolean().default(false),
  metadata:   z.record(z.unknown()).optional(),
});

type RAGResponse = z.infer<typeof RAGResponseSchema>;
```

### Integration with OpenAI (TypeScript SDK)

```typescript
import OpenAI from "openai";
import { zodResponseFormat } from "openai/helpers/zod";
import { z } from "zod";

const client = new OpenAI();

const TicketClassificationSchema = z.object({
  category: z.string(),
  priority: z.number().int().min(1).max(5),
  summary:  z.string(),
});

const response = await client.beta.chat.completions.parse({
  model: "gpt-4o",
  messages: [...],
  response_format: zodResponseFormat(TicketClassificationSchema, "ticket_classification"),
});

const result = response.choices[0].message.parsed;
// result is fully typed as z.infer<typeof TicketClassificationSchema>
```

---

## Pydantic vs Zod: Quick Comparison

| Feature | Pydantic (Python) | Zod (TypeScript) |
|---------|-------------------|------------------|
| Type coercion | Yes (e.g. string → float) | No by default (strict) |
| Enums | `str` or `int` Enum classes | `z.enum([...])` |
| Nested models | `BaseModel` composition | `z.object()` composition |
| Optional fields | `Optional[T]` or default value | `.optional()` or `.default()` |
| Custom validators | `@field_validator` | `.refine()` or `.transform()` |
| OpenAI integration | `client.beta.chat.completions.parse()` | `zodResponseFormat()` |
| Error format | `ValidationError` with `.errors()` | `ZodError` with `.issues` |

---

## Best Practices

1. **Match your schema to your prompt** — the field names and descriptions in your schema should mirror what you tell the model to produce.
2. **Use enums for constrained values** — never leave a `category` field as a free string if you have a known set.
3. **Add range constraints** — `ge=0, le=1` for confidence scores; `min_length` for reasoning fields.
4. **Handle `ValidationError` explicitly** — log the full error detail, not just the message.
5. **Version your schemas** — when you change a schema, update the prompt and tests together.
6. **Don't over-validate** — avoid validators that call external services or the LLM itself; keep validation synchronous and fast.

---

## Further Reading

- [Pydantic documentation](https://docs.pydantic.dev/)
- [Zod documentation](https://zod.dev/)
- [OpenAI — Structured Outputs with Pydantic](https://platform.openai.com/docs/guides/structured-outputs#pydantic-models)
- [OpenAI — Structured Outputs with Zod](https://platform.openai.com/docs/guides/structured-outputs#zod-schemas)
