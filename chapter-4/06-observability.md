# Minimal Observability: Logging Tool Calls, Inputs, Outputs, Errors, and Results

An agentic loop is harder to debug than a regular API call because its behavior is non-deterministic and multi-step. Without structured logging, a failed agent run leaves you with no understanding of what happened, which tool misbehaved, or how much it cost. Minimal observability is non-negotiable for production.

---

## What to Log (and What Not To)

### Log these — always

| Item | Why |
|------|-----|
| `correlation_id` | Ties all logs from one user request together |
| `session_id` | Ties all steps from one agent run together |
| Tool name + arguments | What the LLM decided to do |
| Tool result (summary) | What the tool returned |
| Tool execution time (ms) | Identify slow tools |
| Step number | Trace the execution order |
| Token counts (per step and cumulative) | Cost accountability |
| `finish_reason` per LLM call | Understand why the loop progressed or stopped |
| Errors and their type | Distinguishable failures |

### Log carefully (may contain PII)

| Item | Handling |
|------|---------|
| User message | Truncate and redact before logging |
| Tool arguments with user data | Redact fields like email, name, address |
| LLM response text | Log a hash or a preview, not the full content in high-sensitivity contexts |

### Never log

- Passwords, API keys, secrets in environment variables
- Full credit card numbers (log last 4 only)
- Full SSNs or government IDs
- Medical records

---

## Structured Log Format

Use a structured log per event. JSON is the most common format for log aggregation systems (Datadog, CloudWatch, Loki, etc.):

```python
import logging
import json
import time
from datetime import datetime, timezone

logger = logging.getLogger("agent")

def log_tool_call(
    correlation_id: str,
    session_id: str,
    step: int,
    tool_name: str,
    args: dict,
    result: dict | None,
    error: str | None,
    duration_ms: float,
):
    logger.info(
        "tool_call",
        extra={
            "event": "tool_call",
            "correlation_id": correlation_id,
            "session_id": session_id,
            "step": step,
            "tool_name": tool_name,
            "tool_args": redact_sensitive(args),
            "tool_result_summary": summarize_result(result) if result else None,
            "error": error,
            "duration_ms": round(duration_ms),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )
```

---

## Redacting Sensitive Arguments

Define a list of field names to redact before they touch any log:

```python
SENSITIVE_FIELDS = {
    "password", "api_key", "token", "secret",
    "credit_card", "card_number", "ssn",
    "email", "phone", "address",
}

def redact_sensitive(data: dict, redacted_value: str = "[REDACTED]") -> dict:
    return {
        k: redacted_value if k.lower() in SENSITIVE_FIELDS else v
        for k, v in data.items()
    }
```

```python
# Before logging:
args = {"customer_id": "cust_001", "email": "user@example.com", "amount": 99.0}
safe_args = redact_sensitive(args)
# → {"customer_id": "cust_001", "email": "[REDACTED]", "amount": 99.0}
```

---

## Summarizing Tool Results

Full tool results can be large. Log a summary — enough to debug but not wasteful:

```python
def summarize_result(result: dict, max_items: int = 3, max_str_len: int = 200) -> dict:
    summary = {}
    for k, v in result.items():
        if isinstance(v, list):
            summary[k] = f"[{len(v)} items]" if len(v) > max_items else v[:max_items]
        elif isinstance(v, str) and len(v) > max_str_len:
            summary[k] = v[:max_str_len] + "..."
        else:
            summary[k] = v
    return summary
```

---

## Instrumenting the Agent Loop

Wrap every tool execution with timing and structured logging:

```python
import time

def instrumented_tool_execute(
    tool_name: str,
    args: dict,
    context: AgentContext,
    step: int,
    correlation_id: str,
    session_id: str,
) -> dict:
    t0 = time.perf_counter()
    error = None
    result = None

    try:
        result = authorized_tool_execute(tool_name, args, context)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        result = {"error": str(e), "error_code": "EXECUTION_ERROR"}
    finally:
        duration_ms = (time.perf_counter() - t0) * 1000
        log_tool_call(
            correlation_id=correlation_id,
            session_id=session_id,
            step=step,
            tool_name=tool_name,
            args=args,
            result=result,
            error=error,
            duration_ms=duration_ms,
        )

    return result
```

---

## Logging LLM Calls

Each LLM call in the loop should also produce a log entry:

```python
def log_llm_call(
    correlation_id: str,
    session_id: str,
    step: int,
    model: str,
    input_tokens: int,
    output_tokens: int,
    finish_reason: str,
    duration_ms: float,
    cumulative_cost_usd: float,
):
    logger.info(
        "llm_call",
        extra={
            "event": "llm_call",
            "correlation_id": correlation_id,
            "session_id": session_id,
            "step": step,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "finish_reason": finish_reason,
            "duration_ms": round(duration_ms),
            "cumulative_cost_usd": round(cumulative_cost_usd, 6),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )
```

---

## Agent Run Summary Log

At the end of every agent run — success or failure — emit a summary log that captures the full picture:

```python
def log_agent_run_summary(
    correlation_id: str,
    session_id: str,
    result: AgentResult,
    user_id: str,
):
    logger.info(
        "agent_run_complete",
        extra={
            "event": "agent_run_complete",
            "correlation_id": correlation_id,
            "session_id": session_id,
            "user_id": user_id,
            "steps_used": result.steps_used,
            "stopped_reason": result.stopped_reason,
            "total_tool_calls": len(result.tool_calls_log),
            "total_cost_usd": round(result.total_cost_usd, 6),
            "succeeded": result.stopped_reason == "completed",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )
```

---

## Execution Log in the API Response

The Chapter 4 project contract requires returning an `execution_log` in every response. Build it from the tool calls log:

```python
from pydantic import BaseModel

class ToolCallRecord(BaseModel):
    step: int
    tool_name: str
    args: dict
    result_summary: dict
    duration_ms: float
    error: str | None = None

class AssistantResponse(BaseModel):
    response: str
    execution_log: list[ToolCallRecord]

def build_response(answer: str, tool_log: list[dict]) -> AssistantResponse:
    return AssistantResponse(
        response=answer,
        execution_log=[
            ToolCallRecord(
                step=entry["step"],
                tool_name=entry["tool"],
                args=redact_sensitive(entry.get("args", {})),
                result_summary=summarize_result(json.loads(entry.get("result", "{}"))),
                duration_ms=entry.get("duration_ms", 0),
                error=entry.get("error"),
            )
            for entry in tool_log
        ],
    )
```

---

## Key Metrics to Track (Dashboard)

| Metric | Description | Alert threshold |
|--------|-------------|----------------|
| `tool_error_rate` | % of tool calls that return an error | > 5% |
| `avg_steps_per_run` | Average loop iterations per request | Trending up = regression |
| `p95_tool_duration_ms` | 95th percentile tool execution time | > 2000ms |
| `avg_cost_per_run_usd` | Average cost per agent request | > $0.10 |
| `max_steps_hit_rate` | % of runs that hit max_steps | > 2% |
| `budget_exceeded_rate` | % of runs that hit cost/token budget | > 1% |

---

## Further Reading

- [Langfuse — LLM observability](https://langfuse.com/docs)
- [LangSmith — Tracing agent runs](https://docs.smith.langchain.com/)
- [OpenTelemetry — Python instrumentation](https://opentelemetry-python.readthedocs.io/)
- [AI Engineer Roadmap — LLMOps](https://roadmap.sh/ai-engineer)
