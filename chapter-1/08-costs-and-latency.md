# Costs and Latency: Token Concepts and Basic Per-Request Caching

Understanding how LLM APIs are priced and where latency comes from is essential for building systems that are both economically viable and fast enough for production use.

---

## How LLM Costs Work

### The token billing model

LLM APIs charge by the number of tokens processed. Every API call has two components:

| Component | What it is | Typical cost |
|-----------|-----------|-------------|
| **Input tokens** | Tokens in your request (system prompt + history + user message) | Lower per-token |
| **Output tokens** | Tokens the model generates | Higher per-token (2–4x) |

**Example pricing (approximate, mid-2025):**

| Model | Input (per 1M tokens) | Output (per 1M tokens) |
|-------|-----------------------|------------------------|
| GPT-4o | $2.50 | $10.00 |
| GPT-4o mini | $0.15 | $0.60 |
| Claude 3.5 Sonnet | $3.00 | $15.00 |
| Gemini 1.5 Flash | $0.075 | $0.30 |

> Prices change frequently. Always check the provider's pricing page before estimating costs.

### Token counting

```python
import tiktoken

def count_tokens(text: str, model: str = "gpt-4o") -> int:
    enc = tiktoken.encoding_for_model(model)
    return len(enc.encode(text))

def estimate_request_cost(
    input_text: str,
    output_tokens: int,
    model: str = "gpt-4o",
    input_price_per_1m: float = 2.50,
    output_price_per_1m: float = 10.00,
) -> float:
    input_tokens = count_tokens(input_text, model)
    cost = (input_tokens / 1_000_000 * input_price_per_1m) + \
           (output_tokens / 1_000_000 * output_price_per_1m)
    return cost

# Example
cost = estimate_request_cost(
    input_text="Classify the following support ticket: My order hasn't arrived.",
    output_tokens=50,
)
print(f"Estimated cost: ${cost:.6f}")
```

### Logging token usage

Always read `usage` from the API response — it tells you exactly what was billed:

```python
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[...],
)

usage = response.usage
print(f"Input tokens:  {usage.prompt_tokens}")
print(f"Output tokens: {usage.completion_tokens}")
print(f"Total tokens:  {usage.total_tokens}")

# Log for observability
logger.info("llm_call_complete", extra={
    "correlation_id": cid,
    "model": response.model,
    "input_tokens": usage.prompt_tokens,
    "output_tokens": usage.completion_tokens,
    "estimated_cost_usd": estimate_cost(usage),
})
```

---

## Where Latency Comes From

LLM latency has two distinct components:

### Time to First Token (TTFT)

The time from sending the request to receiving the first generated token. Affected by:
- **Input token count** — more input tokens = more processing before generation starts.
- **Model size** — larger models are slower.
- **Server load** — provider infrastructure congestion.
- **Prompt caching** — cached prompts can dramatically reduce TTFT (see below).

### Time per Output Token (generation speed)

Once generation starts, tokens stream at a roughly constant rate. Affected by:
- **Model size**.
- **Output token count** — more requested output = longer total time.
- **Hardware** (for self-hosted models).

### Typical end-to-end latencies (reference)

| Model | TTFT (p50) | Tokens/sec | 500-token response |
|-------|-----------|------------|-------------------|
| GPT-4o | ~0.5s | ~80 | ~7s |
| GPT-4o mini | ~0.3s | ~120 | ~5s |
| Claude 3.5 Sonnet | ~0.6s | ~75 | ~7s |
| Llama 3.1 8B (local) | ~0.2s | ~100 | ~5s |

---

## Basic Per-Request Caching

Caching is the most impactful cost and latency optimization available without changing the model.

### 1. Prompt caching (provider-level)

OpenAI and Anthropic automatically cache the prefix of your input prompt when it exceeds a threshold (~1024 tokens for OpenAI). Subsequent requests with the same prefix pay a lower price for cached input tokens and have lower TTFT.

**How to leverage it:**
- Put static content (system prompt, reference documents, few-shot examples) at the **beginning** of the context — the part that doesn't change between requests.
- Put dynamic content (user message, conversation history) at the **end**.

```
┌─────────────────────────────────────────────────┐
│  [CACHED] System prompt (large, static)         │
│  [CACHED] Reference documentation               │
│  [CACHED] Few-shot examples                     │
│  ─────────────────────────────────────────────  │
│  [NOT CACHED] User message (changes per request)│
└─────────────────────────────────────────────────┘
```

**Cost impact:**
- OpenAI cached input tokens: 50% discount.
- Anthropic cached input tokens: up to 90% discount (with explicit cache control headers).

```python
# Check how many tokens were served from cache
usage = response.usage
cached = getattr(usage, "prompt_tokens_details", None)
if cached:
    print(f"Cached tokens: {cached.cached_tokens}")
    print(f"Cache savings: {cached.cached_tokens * 0.5:.0f} tokens worth of cost")
```

### 2. Application-level caching (exact match)

For identical inputs, cache the full response. Useful for:
- FAQ-style applications where the same questions recur.
- Batch processing pipelines with repeated prompts.
- Development and testing (avoid paying for the same call repeatedly).

```python
import hashlib
import json
import redis

cache = redis.Redis(host="localhost", port=6379, decode_responses=True)
CACHE_TTL = 3600  # 1 hour

def cache_key(messages: list[dict], model: str, temperature: float) -> str:
    payload = json.dumps({"messages": messages, "model": model, "temperature": temperature}, sort_keys=True)
    return f"llm:{hashlib.sha256(payload.encode()).hexdigest()}"

def call_llm_cached(client, messages: list[dict], temperature: float = 0.0) -> str:
    key = cache_key(messages, model="gpt-4o", temperature=temperature)

    # Only cache deterministic calls (temperature=0)
    if temperature == 0.0:
        cached = cache.get(key)
        if cached:
            return cached

    response = client.chat.completions.create(
        model="gpt-4o",
        temperature=temperature,
        messages=messages,
    )
    result = response.choices[0].message.content

    if temperature == 0.0:
        cache.setex(key, CACHE_TTL, result)

    return result
```

> **Important:** Only cache deterministic calls (`temperature=0`). Caching creative or conversational responses produces stale, contextually wrong answers.

### 3. Semantic caching

Cache based on semantic similarity rather than exact match. If a new question is very similar to a cached question, return the cached answer.

This is more complex but highly effective for customer support or FAQ systems. Libraries like [GPTCache](https://github.com/zilliztech/GPTCache) or custom implementations using your existing vector store can power this.

```
New question: "How do I reset my password?"
Cached question: "What's the process for password reset?" → similarity 0.94 → cache hit
```

---

## Cost Optimization Strategies

| Strategy | Savings potential | Complexity |
|----------|------------------|-----------|
| Use a smaller model for simple tasks | 80–95% | Low |
| Prompt caching (static prefix) | 30–50% on input | Low |
| Exact-match caching | 100% on repeated inputs | Medium |
| Reduce output tokens (concise prompts) | 20–40% | Low |
| Semantic caching | 50–80% on high-repeat workloads | High |
| Batching requests | Varies (async efficiency) | Medium |

### Model selection by task

```python
def select_model(task: str) -> str:
    # Use the cheapest model that can reliably do the job
    simple_tasks = {"classify", "extract", "summarize_short"}
    complex_tasks = {"reason", "analyze", "generate_code", "multi_step"}

    if task in simple_tasks:
        return "gpt-4o-mini"   # ~20x cheaper than gpt-4o
    elif task in complex_tasks:
        return "gpt-4o"
    else:
        return "gpt-4o-mini"   # default to cheaper
```

---

## Latency Optimization Strategies

| Strategy | Impact | Notes |
|----------|--------|-------|
| Use streaming | Improves perceived latency | Start rendering before response completes |
| Reduce input token count | Reduces TTFT | Shorter system prompts, less history |
| Prompt caching | Reduces TTFT on repeated prefixes | Requires stable prompt structure |
| Use a faster/smaller model | 2–5x faster | May reduce quality |
| Async / concurrent calls | Parallelizes multi-step pipelines | Requires careful orchestration |
| Self-host smaller models | Sub-100ms on GPU | Higher ops overhead |

---

## Per-Request Observability Template

```python
import time

def instrumented_llm_call(client, messages, correlation_id: str) -> str:
    t0 = time.perf_counter()

    response = client.chat.completions.create(
        model="gpt-4o",
        temperature=0.0,
        messages=messages,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000
    usage = response.usage

    logger.info("llm_request", extra={
        "correlation_id": correlation_id,
        "model": response.model,
        "latency_ms": round(elapsed_ms),
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cost_usd": (usage.prompt_tokens / 1e6 * 2.50) + (usage.completion_tokens / 1e6 * 10.00),
    })

    return response.choices[0].message.content
```

---

## Further Reading

- [OpenAI — Pricing](https://openai.com/api/pricing)
- [OpenAI — Prompt caching](https://platform.openai.com/docs/guides/prompt-caching)
- [Anthropic — Prompt caching](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching)
- [tiktoken — OpenAI tokenizer](https://github.com/openai/tiktoken)
- [GPTCache — Semantic caching](https://github.com/zilliztech/GPTCache)
