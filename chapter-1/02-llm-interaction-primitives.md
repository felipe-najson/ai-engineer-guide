# LLM Interaction Primitives: Roles, Context, and Window Limits

Understanding how to structure input to an LLM is the most fundamental skill in AI engineering. This document covers the building blocks of every API call.

---

## The Message Role System

Modern LLMs (OpenAI, Anthropic, Gemini, etc.) use a **chat completion** format where the input is a list of **messages**, each with a `role`. The three core roles are:

### `system`

The system message is the **instruction layer**. It sets the model's persona, behavior rules, output format, and constraints. It is processed first and carries the highest authority.

```python
{
    "role": "system",
    "content": "You are a customer support assistant for Acme Corp. "
               "Only answer questions related to our products. "
               "Always respond in JSON with the fields: answer, confidence."
}
```

**Best practices:**

- Place all behavioral rules here, not in user messages (users can override user-level instructions more easily).
- Keep it focused: one persona, one purpose.
- Use delimiters (e.g. `<rules>`, `---`) to separate sections when the system prompt is long.

### `user`

The user message is the **input layer** — what the human (or your application) is sending. In production systems, this is typically constructed programmatically.

```python
{
    "role": "user",
    "content": "My order #1234 hasn't arrived yet. What should I do?"
}
```

**Engineering note:** Never trust `user` content blindly. It must be sanitized before being embedded in a prompt to prevent **Prompt Injection** (covered in Chapter 6).

### `assistant`

The assistant message represents **prior model responses** in a conversation. Including them in the message array allows multi-turn dialogue.

```python
{
    "role": "assistant",
    "content": "I'm sorry to hear that. Let me look into order #1234 for you."
}
```

### Complete example (multi-turn)

```python
messages = [
    {"role": "system",    "content": "You are a helpful support agent."},
    {"role": "user",      "content": "What is your return policy?"},
    {"role": "assistant", "content": "Our return policy allows returns within 30 days."},
    {"role": "user",      "content": "What if the item is damaged?"},
]
```

---

## How Roles Affect Model Behavior

| Role        | Who writes it       | Can user override it?                | Authority  |
| ----------- | ------------------- | ------------------------------------ | ---------- |
| `system`    | Your application    | Harder — requires explicit jailbreak | Highest    |
| `user`      | End user / app      | Yes, freely                          | Medium     |
| `assistant` | Model (or injected) | N/A — it's past output               | Historical |

**Key insight:** Instructions in `system` are harder to override than in `user`. Always put safety constraints and output format requirements in the system prompt.

---

## Context Window

The **context window** is the total number of tokens the model can process in a single inference call. It includes all messages (system + history + current user input + any injected documents).

### Anatomy of a context

```
┌─────────────────────────────────────────────────┐
│  system prompt           (~300–2,000 tokens)     │
│  conversation history    (grows with turns)      │
│  retrieved documents     (RAG context)           │
│  current user message    (~50–500 tokens)        │
│  ─────────────────────────────────────────────  │
│  [model generates output here]                  │
└─────────────────────────────────────────────────┘
         ◄──────── context window limit ──────────►
```

### Typical limits (as of 2025)

| Model             | Max context |
| ----------------- | ----------- |
| GPT-4o            | 128K tokens |
| GPT-4o mini       | 128K tokens |
| Claude 3.5 Sonnet | 200K tokens |
| Gemini 1.5 Pro    | 1M tokens   |
| Llama 3.1 70B     | 128K tokens |

---

## Truncation Strategies

When the accumulated context exceeds the limit, you must decide what to drop. Never let the API silently truncate — manage it explicitly.

### 1. Sliding window (drop oldest turns)

Keep the system prompt and the last N messages. Simple but loses early context.

```python
MAX_TOKENS = 4096
SYSTEM_RESERVE = 500

def trim_messages(messages: list[dict], max_tokens: int) -> list[dict]:
    system = [m for m in messages if m["role"] == "system"]
    history = [m for m in messages if m["role"] != "system"]

    # drop oldest non-system messages until within limit
    while count_tokens(system + history) > max_tokens:
        history.pop(0)

    return system + history
```

### 2. Summarization

Compress old conversation turns into a single summary message before they exceed the limit. Preserves semantic content but adds latency.

### 3. Selective retention

Tag messages by importance and drop low-priority ones first (e.g. tool call results, intermediate thoughts).

### 4. RAG-aware truncation

When injecting retrieved documents, allocate a fixed budget for the retrieval context and trim retrieved chunks to fit — never the system prompt.

---

## Practical Guidelines

| Concern                 | Recommendation                                                  |
| ----------------------- | --------------------------------------------------------------- |
| Output format           | Specify in `system`, not `user`                                 |
| Sensitive constraints   | Always in `system`                                              |
| Conversation history    | Manage token budget explicitly                                  |
| Retrieved context (RAG) | Reserve a fixed token window; truncate chunks, not instructions |
| User input              | Sanitize before including in any message                        |

---

## Further Reading

- [OpenAI — Message roles](https://platform.openai.com/docs/guides/text-generation)
- [Anthropic — System prompts](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/system-prompts)
- [AI Engineer Roadmap — Introduction](https://roadmap.sh/ai-engineer)
