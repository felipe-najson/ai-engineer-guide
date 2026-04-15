# Service Protection: Per-User Rate Limiting, Quotas, and Anti-Abuse Controls

LLM APIs are expensive. A single user making thousands of requests per minute — whether maliciously or accidentally — can exhaust your budget in minutes and degrade service for everyone else. Service protection controls enforce fair use and prevent your infrastructure from being used as an attack vector.

---

## The Threat Model

| Threat | Description | Impact |
|--------|-------------|--------|
| **Request flooding** | Single user hammers the API | Cost spike, service degradation |
| **Prompt stuffing** | Sends enormous input tokens per request | Cost spike |
| **Automated scraping** | Bot extracts knowledge base via repeated queries | Data exfiltration |
| **Credential sharing** | One API key used by thousands of users | Budget exhaustion |
| **Cost amplification** | Crafts queries that trigger expensive tool chains | Budget exhaustion |

---

## Rate Limiting Architecture

Rate limiting operates at multiple layers. Each layer catches a different attack vector:

```
                    ┌────────────────────┐
Request comes in    │  Nginx / CDN layer │ ← IP-based rate limiting
                    └────────┬───────────┘
                             │
                    ┌────────▼───────────┐
                    │ API Gateway layer  │ ← API key / tenant rate limiting
                    └────────┬───────────┘
                             │
                    ┌────────▼───────────┐
                    │  Application layer │ ← Per-user, per-endpoint limits
                    └────────┬───────────┘
                             │
                    ┌────────▼───────────┐
                    │  Budget guard      │ ← Token and cost quotas
                    └────────────────────┘
```

---

## 1. Per-User Rate Limiting with FastAPI + slowapi

```bash
pip install slowapi redis
```

```python
from fastapi import FastAPI, Request, HTTPException
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

app = FastAPI()

def get_user_id(request: Request) -> str:
    """Extract user ID from auth header for per-user limits."""
    user_id = getattr(request.state, "user_id", None)
    return user_id or get_remote_address(request)

limiter = Limiter(
    key_func=get_user_id,
    storage_uri="redis://localhost:6379",
    strategy="fixed-window",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.post("/ask")
@limiter.limit("20/minute")        # 20 requests per minute per user
@limiter.limit("200/hour")         # 200 requests per hour per user
@limiter.limit("1000/day")         # 1000 requests per day per user
async def ask(request: Request, question: str):
    return await run_rag_pipeline(question)

@app.post("/research")
@limiter.limit("5/minute")         # Research is heavier — stricter limit
@limiter.limit("50/hour")
async def research(request: Request, topic: str):
    return await run_research_pipeline(topic)
```

### Rate limit response format

```python
# When the rate limit is exceeded, return structured JSON
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded

async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={
            "error": "rate_limit_exceeded",
            "message": f"Rate limit reached: {exc.detail}",
            "retry_after_seconds": 60,
        },
        headers={"Retry-After": "60"},
    )

app.add_exception_handler(RateLimitExceeded, rate_limit_handler)
```

---

## 2. Token and Cost Quotas

Rate limiting counts requests. Quotas enforce spending limits. A user could stay under the request rate limit while spending 100x the budget by sending huge prompts.

### Per-request token budget

Enforce at the application layer before the LLM call:

```python
MAX_INPUT_TOKENS_PER_REQUEST = 8_000
MAX_OUTPUT_TOKENS_PER_REQUEST = 2_000

def validate_request_budget(messages: list[dict]) -> None:
    import tiktoken
    enc = tiktoken.encoding_for_model("gpt-4o")
    total_tokens = sum(len(enc.encode(m["content"])) for m in messages)

    if total_tokens > MAX_INPUT_TOKENS_PER_REQUEST:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "input_too_long",
                "message": f"Input exceeds {MAX_INPUT_TOKENS_PER_REQUEST} tokens.",
                "input_tokens": total_tokens,
            },
        )
```

### Daily cost quota per user

```python
import redis

r = redis.Redis(host="localhost", port=6379)

DAILY_COST_LIMIT_USD = 5.00  # $5/day per user

def check_and_record_cost(user_id: str, cost_usd: float) -> None:
    key = f"cost:{user_id}:{datetime.utcnow().date()}"
    pipe = r.pipeline()
    pipe.incrbyfloat(key, cost_usd)
    pipe.expire(key, 86400)  # expire after 24 hours
    results = pipe.execute()

    cumulative = float(results[0])
    if cumulative > DAILY_COST_LIMIT_USD:
        raise HTTPException(
            status_code=429,
            detail={
                "error": "daily_quota_exceeded",
                "message": "Daily usage limit reached.",
                "quota_usd": DAILY_COST_LIMIT_USD,
                "used_usd": round(cumulative, 4),
            },
        )
```

---

## 3. Input Validation Against Abuse Patterns

```python
MAX_QUESTION_LENGTH = 2000   # characters
MIN_QUESTION_LENGTH = 3

def validate_input(question: str) -> None:
    if len(question) < MIN_QUESTION_LENGTH:
        raise HTTPException(status_code=400, detail="Question is too short.")

    if len(question) > MAX_QUESTION_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Question exceeds {MAX_QUESTION_LENGTH} characters.",
        )

    # Detect token stuffing — repeated whitespace/content to inflate context
    if len(question) > 500 and len(set(question.split())) < 10:
        raise HTTPException(status_code=400, detail="Suspicious input pattern.")
```

---

## 4. Concurrent Request Limiting

Prevent a single user from holding many concurrent long-running connections:

```python
from collections import defaultdict
from threading import Semaphore

MAX_CONCURRENT_PER_USER = 3

_user_semaphores: dict[str, Semaphore] = defaultdict(lambda: Semaphore(MAX_CONCURRENT_PER_USER))

class ConcurrencyGuard:
    def __init__(self, user_id: str):
        self.user_id = user_id
        self.semaphore = _user_semaphores[user_id]
        self.acquired = False

    def __enter__(self):
        self.acquired = self.semaphore.acquire(blocking=False)
        if not self.acquired:
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "too_many_concurrent_requests",
                    "message": f"Maximum {MAX_CONCURRENT_PER_USER} concurrent requests per user.",
                },
            )
        return self

    def __exit__(self, *_):
        if self.acquired:
            self.semaphore.release()

# Usage
@app.post("/research")
async def research(request: Request, topic: str):
    user_id = request.state.user_id
    with ConcurrencyGuard(user_id):
        return await run_research_pipeline(topic)
```

---

## 5. Anti-Abuse Detection

Beyond rate limits, detect and flag anomalous behavioral patterns:

```python
import redis
from datetime import timedelta

r = redis.Redis(host="localhost", port=6379)

ANOMALY_THRESHOLDS = {
    "distinct_questions_per_minute": 15,    # normal users don't ask 15 different things per minute
    "avg_similarity_threshold": 0.95,       # very similar questions = scraping pattern
    "identical_question_ratio": 0.8,        # >80% identical = obvious scraping
}

def record_and_check_for_scraping(user_id: str, question: str) -> bool:
    """Returns True if scraping pattern is detected."""
    key = f"questions:{user_id}"
    pipe = r.pipeline()
    pipe.lpush(key, question[:100])
    pipe.ltrim(key, 0, 49)          # keep last 50 questions
    pipe.expire(key, 300)            # 5-minute window
    pipe.execute()

    recent = [q.decode() for q in r.lrange(key, 0, -1)]
    if len(recent) < 10:
        return False

    # Check for repetitive scraping
    unique_ratio = len(set(recent)) / len(recent)
    if unique_ratio < (1 - ANOMALY_THRESHOLDS["identical_question_ratio"]):
        logger.warning("scraping_pattern_detected", extra={
            "user_id": user_id,
            "unique_ratio": unique_ratio,
        })
        return True

    return False
```

---

## 6. Graduated Response to Violations

Rather than immediately hard-blocking users, use a graduated escalation:

```python
from enum import Enum

class ViolationLevel(str, Enum):
    warn    = "warn"       # Log it, add response header
    slow    = "slow"       # Add 2-second artificial delay
    throttle = "throttle"  # Reduce to 1 request/minute
    block   = "block"      # 403, requires manual review

VIOLATION_ESCALATION = {
    1: ViolationLevel.warn,
    3: ViolationLevel.slow,
    5: ViolationLevel.throttle,
    10: ViolationLevel.block,
}

def handle_violation(user_id: str, violation_type: str) -> ViolationLevel:
    key = f"violations:{user_id}:{violation_type}"
    count = r.incr(key)
    r.expire(key, 3600)  # reset after 1 hour

    level = ViolationLevel.warn
    for threshold, action in sorted(VIOLATION_ESCALATION.items(), reverse=True):
        if count >= threshold:
            level = action
            break

    logger.warning("user_violation", extra={
        "user_id": user_id,
        "violation_type": violation_type,
        "count": count,
        "level": level,
    })
    return level
```

---

## Response Headers for API Clients

Return rate-limit state in response headers so clients can self-throttle:

```python
from fastapi import Response

@app.post("/ask")
async def ask(request: Request, question: str, response: Response):
    user_id = request.state.user_id

    # Get current usage
    used = get_current_request_count(user_id, window="minute")
    limit = 20

    response.headers["X-RateLimit-Limit"] = str(limit)
    response.headers["X-RateLimit-Remaining"] = str(max(0, limit - used))
    response.headers["X-RateLimit-Reset"] = str(int(time.time()) + 60)

    return await run_rag_pipeline(question)
```

---

## Rate Limit Configuration Reference

| Endpoint | Per-minute | Per-hour | Per-day | Cost quota |
|----------|-----------|---------|---------|------------|
| `POST /ask` | 20 | 200 | 1000 | $5/day |
| `POST /research` | 5 | 50 | 200 | $5/day |
| `POST /ingest` | 10 | 100 | 500 | — |
| `GET /health` | 100 | — | — | — |

Keep this configuration in version control and environment-specific config (not hardcoded).

---

## Further Reading

- [slowapi — Rate limiting for FastAPI](https://slowapi.readthedocs.io/)
- [Redis — Rate limiting patterns](https://redis.io/glossary/rate-limiting/)
- [OWASP — API Security Top 10: API4 — Rate Limiting](https://owasp.org/www-project-api-security/)
- [Stripe — Rate limits and best practices](https://stripe.com/docs/rate-limits)
