# Resilience: Timeouts, Retries with Backoff, and Basic Rate Limiting

LLM APIs are external, probabilistic services. They can be slow, throttled, or transiently unavailable. A production AI service must be designed to handle these conditions gracefully, without cascading failures or runaway costs.

---

## The Three Pillars of LLM Resilience

| Pillar | What it handles |
|--------|----------------|
| **Timeouts** | Requests that hang indefinitely |
| **Retries with exponential backoff** | Transient failures and rate limits |
| **Rate limiting** | Protecting your own service from overload or abuse |

---

## 1. Timeouts

LLM inference can be slow — especially for large context windows or under high load. Without timeouts, a single slow request can block a thread/coroutine indefinitely.

### Types of timeouts

| Timeout type | What it covers |
|-------------|---------------|
| **Connect timeout** | Time to establish the TCP/TLS connection |
| **Read timeout** | Time to wait for the first byte of response |
| **Total timeout** | End-to-end wall clock time for the full request |

For streaming responses, set a **read timeout** per chunk rather than a total timeout.

### Setting timeouts (Python / OpenAI SDK)

```python
from openai import OpenAI
import httpx

client = OpenAI(
    timeout=httpx.Timeout(
        connect=5.0,   # 5s to establish connection
        read=30.0,     # 30s to receive response
        write=10.0,
        pool=5.0,
    )
)
```

### Setting timeouts (TypeScript / OpenAI SDK)

```typescript
import OpenAI from "openai";

const client = new OpenAI({
  timeout: 30_000,  // 30 seconds total, in milliseconds
  maxRetries: 0,    // disable SDK-level retries if handling manually
});
```

### What to do on timeout

```python
from openai import APITimeoutError

try:
    response = client.chat.completions.create(...)
except APITimeoutError:
    logger.warning("LLM request timed out", extra={"correlation_id": cid})
    raise ServiceUnavailableError("The AI service is temporarily slow. Please try again.")
```

---

## 2. Retries with Exponential Backoff

Some failures are transient: rate limit exceeded, temporary server errors (500/503), or network hiccups. Retrying with a delay resolves most of these automatically.

### Why exponential backoff?

Retrying immediately after a failure often just worsens congestion. Exponential backoff adds increasing delays between attempts, giving the server time to recover. Adding **jitter** (randomness) prevents synchronized retry storms from multiple clients.

### Backoff formula

```
delay = base * (2 ^ attempt) + random_jitter
```

| Attempt | Base | 2^n | Jitter | Typical delay |
|---------|------|-----|--------|---------------|
| 1 | 1s | 2s | ±0.5s | ~2s |
| 2 | 1s | 4s | ±1s | ~4s |
| 3 | 1s | 8s | ±2s | ~8s |

### Implementation (Python)

```python
import time
import random
from openai import RateLimitError, APIStatusError, APITimeoutError

def call_with_backoff(
    fn,
    *args,
    max_attempts: int = 4,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    **kwargs,
):
    retryable = (RateLimitError, APIStatusError, APITimeoutError)

    for attempt in range(max_attempts):
        try:
            return fn(*args, **kwargs)
        except retryable as e:
            # Don't retry on client errors that won't self-resolve
            if isinstance(e, APIStatusError) and e.status_code in (400, 401, 403):
                raise

            if attempt == max_attempts - 1:
                raise

            delay = min(base_delay * (2 ** attempt) + random.uniform(0, 1), max_delay)
            print(f"Attempt {attempt + 1} failed ({type(e).__name__}). Retrying in {delay:.1f}s...")
            time.sleep(delay)
```

**Usage:**

```python
response = call_with_backoff(
    client.chat.completions.create,
    model="gpt-4o",
    messages=[...],
    temperature=0.0,
)
```

### Using the `tenacity` library (recommended)

```python
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from openai import RateLimitError, APIStatusError

@retry(
    retry=retry_if_exception_type((RateLimitError, APIStatusError)),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=2, max=60),
    reraise=True,
)
def call_llm(client, messages: list) -> str:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
    )
    return response.choices[0].message.content
```

### What errors are retryable?

| Error | Retryable? | Notes |
|-------|-----------|-------|
| `RateLimitError` (429) | ✓ Yes | Core use case for backoff |
| `APIStatusError` 500/503 | ✓ Yes | Transient server errors |
| `APITimeoutError` | ✓ Yes | Slow response |
| `APIStatusError` 400 | ✗ No | Bad request — fix the input |
| `AuthenticationError` (401) | ✗ No | Fix the API key |
| `ValidationError` (schema) | Conditional | Retry with corrected prompt |

---

## 3. Basic Rate Limiting

Rate limiting protects your service from being overwhelmed by requests — either from legitimate high traffic or abusive usage.

### Two scopes

| Scope | What it protects |
|-------|----------------|
| **Client-side (outbound)** | Your own calls to the LLM API (stay within API tier limits) |
| **Server-side (inbound)** | Your API endpoint (protect against your users hammering your service) |

### Client-side rate limiting (token bucket pattern)

```python
import time
from threading import Lock

class TokenBucket:
    """Simple token bucket rate limiter."""

    def __init__(self, rate: float, capacity: float):
        self.rate = rate          # tokens added per second
        self.capacity = capacity  # max tokens
        self.tokens = capacity
        self.last_refill = time.monotonic()
        self._lock = Lock()

    def consume(self, tokens: float = 1.0) -> bool:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self.last_refill
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
            self.last_refill = now

            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False

    def wait_and_consume(self, tokens: float = 1.0) -> None:
        while not self.consume(tokens):
            time.sleep(0.1)

# Allow max 10 requests/second, burst up to 20
llm_limiter = TokenBucket(rate=10, capacity=20)

def rate_limited_call(client, messages):
    llm_limiter.wait_and_consume()
    return client.chat.completions.create(model="gpt-4o", messages=messages)
```

### Server-side rate limiting (FastAPI + slowapi)

```python
from fastapi import FastAPI, Request
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)
app = FastAPI()
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.post("/classify")
@limiter.limit("20/minute")  # 20 requests per minute per IP
async def classify(request: Request, body: ClassifyRequest):
    ...
```

---

## Putting It All Together

```python
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from openai import OpenAI, RateLimitError, APIStatusError, APITimeoutError
import httpx

client = OpenAI(
    timeout=httpx.Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0)
)

@retry(
    retry=retry_if_exception_type((RateLimitError, APIStatusError, APITimeoutError)),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=2, max=60),
    reraise=True,
)
def call_llm_resilient(messages: list[dict]) -> str:
    response = client.chat.completions.create(
        model="gpt-4o",
        temperature=0.0,
        max_tokens=512,
        messages=messages,
    )
    return response.choices[0].message.content
```

---

## Resilience Checklist

- [ ] Set explicit connect and read timeouts — never rely on defaults.
- [ ] Retry only on transient errors (429, 500, 503, timeout) — not on client errors (400, 401).
- [ ] Use exponential backoff with jitter to avoid retry storms.
- [ ] Cap the maximum number of retries (3–5 is typical).
- [ ] Implement server-side rate limiting to protect your API endpoint.
- [ ] Log every retry with attempt number, error type, and delay.
- [ ] Define and test your circuit breaker behavior (what happens after all retries fail?).

---

## Further Reading

- [OpenAI — Error handling and retries](https://platform.openai.com/docs/guides/error-codes)
- [tenacity documentation](https://tenacity.readthedocs.io/)
- [slowapi — Rate limiting for FastAPI](https://github.com/laurentS/slowapi)
- [Google Cloud — Exponential backoff](https://cloud.google.com/iot/docs/how-tos/exponential-backoff)
