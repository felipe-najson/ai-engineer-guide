# Fallbacks: Strategies for Failures, Retries, Alternatives, and Safe Responses

Tools fail. APIs go down, databases time out, rate limits are hit, and the LLM sometimes calls a tool incorrectly. A production agent must degrade gracefully under every failure mode — returning something useful to the user rather than crashing or hallucinating from missing data.

---

## The Fallback Decision Tree

When a tool call fails, your code must decide what to do before returning control to the LLM:

```
Tool call fails
      │
      ▼
Is the error retryable?
  ├── Yes (transient: timeout, rate limit, 503)
  │      │
  │      ▼
  │   Retry with exponential backoff
  │      │
  │      ├── Succeeds → continue
  │      └── Exhausted retries → fall through
  │
  └── No (permanent: auth error, validation failure, permission denied)
         │
         ▼
  Is there an alternative tool?
    ├── Yes → try alternative tool
    └── No
           │
           ▼
    Is a degraded result acceptable?
      ├── Yes → return partial / cached / default data
      └── No → return safe error response to LLM
```

---

## Fallback Type 1: Retries with Exponential Backoff

For transient failures (network errors, rate limits, temporary server errors), retry before giving up. See also `chapter-1/07-resilience.md` for the general retry pattern.

```python
import time, random
from typing import Callable, TypeVar

T = TypeVar("T")

RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}

def retry_with_backoff(
    fn: Callable[[], T],
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    retryable_exceptions: tuple = (TimeoutError, ConnectionError),
) -> T:
    last_error = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except retryable_exceptions as e:
            last_error = e
            if attempt == max_attempts - 1:
                raise
            delay = min(base_delay * (2 ** attempt) + random.uniform(0, 0.5), max_delay)
            time.sleep(delay)
    raise last_error


def tool_with_retry(tool_name: str, args: dict) -> dict:
    def _call():
        return TOOL_REGISTRY[tool_name].handler(**args)

    try:
        return retry_with_backoff(_call, max_attempts=3)
    except Exception as e:
        return {"error": str(e), "error_code": "EXHAUSTED_RETRIES", "retryable": False}
```

---

## Fallback Type 2: Alternative Tools

When a tool is unavailable, another tool may serve the same purpose with different data or accuracy.

Define alternative chains in your registry:

```python
TOOL_ALTERNATIVES: dict[str, list[str]] = {
    "get_live_pricing":  ["get_cached_pricing", "get_list_price"],
    "search_crm":        ["search_orders"],   # degraded but better than nothing
    "get_real_time_inventory": ["get_cached_inventory"],
}

def execute_with_alternatives(
    tool_name: str,
    args: dict,
    context: AgentContext,
) -> dict:
    # Try primary
    result = authorized_tool_execute(tool_name, args, context)
    if "error" not in result:
        return result

    # Try alternatives in order
    for alt_name in TOOL_ALTERNATIVES.get(tool_name, []):
        if alt_name not in context.allowed_tools:
            continue
        alt_result = authorized_tool_execute(alt_name, args, context)
        if "error" not in alt_result:
            # Annotate that this came from a fallback
            alt_result["_fallback_from"] = tool_name
            alt_result["_fallback_to"] = alt_name
            return alt_result

    # All alternatives exhausted
    return {
        "error": f"Tool '{tool_name}' and all alternatives failed.",
        "error_code": "ALL_ALTERNATIVES_FAILED",
    }
```

---

## Fallback Type 3: Cached / Stale Data

When live data is unavailable, serving a slightly stale cached result is often better than failing:

```python
import redis
import json

cache = redis.Redis(decode_responses=True)
CACHE_TTL = 300   # 5 minutes

def get_inventory_with_cache(sku: str) -> dict:
    cache_key = f"inventory:{sku}"

    # Try live first
    try:
        result = get_inventory_live(sku)
        cache.setex(cache_key, CACHE_TTL, json.dumps(result))
        return result
    except Exception:
        pass

    # Fall back to cache
    cached = cache.get(cache_key)
    if cached:
        data = json.loads(cached)
        data["_from_cache"] = True
        data["_cache_warning"] = "Live inventory unavailable; data may be up to 5 minutes old."
        return data

    return {
        "error": "Inventory service unavailable and no cached data found.",
        "error_code": "SERVICE_UNAVAILABLE",
    }
```

**Always annotate cached results** so the LLM can relay the caveat to the user.

---

## Fallback Type 4: Default / Safe Values

For non-critical fields where "unknown" is acceptable, return a safe default rather than failing:

```python
def get_product_details(sku: str) -> dict:
    try:
        return db.query_product(sku)
    except ProductNotFoundError:
        return {
            "sku": sku,
            "name": "Unknown product",
            "price": None,
            "available": False,
            "_not_found": True,
        }
    except DatabaseError:
        return {
            "sku": sku,
            "error": "Product details temporarily unavailable.",
            "error_code": "DB_ERROR",
            "retryable": True,
        }
```

---

## Fallback Type 5: Safe Error Response to the LLM

When all fallbacks are exhausted, return a structured error that the LLM can interpret and relay to the user — rather than raising an unhandled exception that crashes the loop:

```python
def safe_error_response(
    tool_name: str,
    error: Exception,
    retryable: bool = False,
) -> dict:
    return {
        "error": f"The '{tool_name}' tool is currently unavailable.",
        "technical_detail": str(error),
        "error_code": type(error).__name__.upper(),
        "retryable": retryable,
        "suggestion": (
            "Please try again in a few minutes."
            if retryable
            else "Please contact support if this persists."
        ),
    }
```

The LLM receives this as the tool result and produces a user-facing message:

```
Tool result: {"error": "The 'get_inventory' tool is currently unavailable.", ...}
LLM response: "I'm sorry, I'm unable to check the inventory right now. Please try again in a few minutes."
```

---

## Fallback Type 6: Human Handoff

For high-stakes failures (payment errors, order cancellations, unresolvable issues), the agent's fallback is to hand off to a human:

```python
def escalate_to_human(reason: str, context: AgentContext, conversation: list[dict]) -> dict:
    # Create a support ticket with the full conversation context
    ticket_id = support_system.create_ticket(
        user_id=context.user_id,
        reason=reason,
        conversation_log=conversation,
        priority="high",
    )
    return {
        "escalated": True,
        "ticket_id": ticket_id,
        "message": (
            f"I've created a support ticket (#{ticket_id}) and a human agent will "
            "follow up with you shortly."
        ),
    }
```

---

## Composing All Fallback Strategies

```python
def robust_tool_execute(
    tool_name: str,
    args: dict,
    context: AgentContext,
    step: int,
    correlation_id: str,
) -> dict:
    t0 = time.perf_counter()

    # 1. Authorization check (fail fast — no retry)
    if tool_name not in context.allowed_tools:
        return {"error": f"Tool '{tool_name}' not permitted.", "error_code": "NOT_ALLOWED"}

    # 2. Retry with backoff for transient errors
    try:
        result = retry_with_backoff(
            fn=lambda: authorized_tool_execute(tool_name, args, context),
            max_attempts=3,
        )
        if "error" not in result:
            return result
    except Exception:
        pass

    # 3. Try alternatives
    result = execute_with_alternatives(tool_name, args, context)
    if "error" not in result:
        return result

    # 4. Safe error response for the LLM
    return safe_error_response(tool_name, Exception("All fallbacks exhausted"))
```

---

## Fallback Strategy Reference

| Failure type | Fallback strategy | Example |
|-------------|-------------------|---------|
| Transient (timeout, 503) | Retry + backoff | DB connection timeout |
| Rate limit (429) | Retry + backoff with longer delay | OpenAI rate limit |
| Alternative data source | Tool alternative chain | Live → cached pricing |
| Not found | Safe default value | `available: false` |
| Permission denied | Inform LLM immediately — no retry | User role too low |
| Parse error | Return error JSON to LLM | Malformed tool args |
| Service outage | Cached data + caveat | Inventory system down |
| Unresolvable | Human handoff + ticket | Payment dispute |

---

## Communicating Fallbacks to the User

The LLM should be transparent about degraded responses. Include a caveat field when data comes from a fallback source:

```python
SYSTEM_PROMPT_ADDITION = """
If a tool result contains "_from_cache": true, mention to the user that the data
may be slightly outdated and offer to retry for the latest information.

If a tool result contains "error", explain the issue to the user in plain language
and suggest what they can do next. Never expose raw error codes to the user.
"""
```

---

## Further Reading

- [AWS — Fallback patterns for resilient systems](https://docs.aws.amazon.com/whitepapers/latest/aws-fault-isolation-boundaries/fallback-pattern.html)
- [Martin Fowler — Circuit Breaker pattern](https://martinfowler.com/bliki/CircuitBreaker.html)
- [Tenacity — Python retry library](https://tenacity.readthedocs.io/)
- [Chapter 1 — Resilience: timeouts and retries](../chapter-1/07-resilience.md)
