# Operational Metrics: Latency, Cost, Tool-Fail Rate, and Abstention Rate

Operational metrics are the quantitative signals that tell you whether your AI pipeline is healthy, getting better, or degrading. Unlike eval metrics (which measure answer quality), operational metrics measure the system's behavior under load — speed, cost, reliability, and safety.

---

## The Four Core Metrics

| Metric | What it measures | Why it matters |
|--------|-----------------|----------------|
| **p50/p95 latency** | Response time distribution | User experience |
| **Cost per request** | Token spend per API call | Budget sustainability |
| **Tool-fail rate** | % of tool calls that error | Agent reliability |
| **Abstention rate** | % of requests where the model declines to answer | Safety and coverage |

---

## 1. Latency: p50 and p95

**p50** (median) tells you what a typical user experiences. **p95** tells you what the worst 5% experience. Both matter — p95 catches tail latencies that p50 hides.

### Why p95, not average

An average latency of 500ms sounds acceptable — but if 5% of requests take 8 seconds, users are abandoning those requests. p95 captures this; average does not.

```
Requests: [200ms, 210ms, 195ms, 220ms, 205ms, ..., 7800ms, 8200ms]
Average:  ~520ms  ← looks fine
p50:      ~210ms  ← typical user sees this
p95:     ~7900ms  ← 1 in 20 users waits 8 seconds
```

### Collecting latency metrics

```python
import time
import statistics
from collections import deque
from threading import Lock

class LatencyTracker:
    def __init__(self, window_size: int = 1000):
        self._samples: deque[float] = deque(maxlen=window_size)
        self._lock = Lock()

    def record(self, latency_ms: float):
        with self._lock:
            self._samples.append(latency_ms)

    def percentile(self, p: float) -> float:
        with self._lock:
            if not self._samples:
                return 0.0
            sorted_samples = sorted(self._samples)
            idx = int(len(sorted_samples) * p / 100)
            return sorted_samples[min(idx, len(sorted_samples) - 1)]

    @property
    def p50(self) -> float:
        return self.percentile(50)

    @property
    def p95(self) -> float:
        return self.percentile(95)

latency_tracker = LatencyTracker()

# Usage in the request handler
async def handle_request(question: str) -> dict:
    t0 = time.perf_counter()
    result = await run_pipeline(question)
    latency_ms = (time.perf_counter() - t0) * 1000
    latency_tracker.record(latency_ms)
    return result
```

### Structured log per request

```python
import logging
logger = logging.getLogger("metrics")

def log_request_metrics(
    correlation_id: str,
    latency_ms: float,
    input_tokens: int,
    output_tokens: int,
    abstained: bool,
    tool_errors: int,
):
    logger.info("request_metrics", extra={
        "event": "request_metrics",
        "correlation_id": correlation_id,
        "latency_ms": round(latency_ms),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": (input_tokens / 1e6 * 2.50) + (output_tokens / 1e6 * 10.00),
        "abstained": abstained,
        "tool_errors": tool_errors,
    })
```

---

## 2. Cost Per Request

Track cumulative token usage per request and convert to USD.

```python
from dataclasses import dataclass

MODEL_PRICING = {
    "gpt-4o":      {"input": 2.50,  "output": 10.00},   # per 1M tokens
    "gpt-4o-mini": {"input": 0.15,  "output": 0.60},
    "claude-3-5-sonnet": {"input": 3.00, "output": 15.00},
}

@dataclass
class RequestCost:
    model: str
    input_tokens: int
    output_tokens: int

    @property
    def total_usd(self) -> float:
        pricing = MODEL_PRICING.get(self.model, {"input": 0, "output": 0})
        return (
            self.input_tokens / 1_000_000 * pricing["input"] +
            self.output_tokens / 1_000_000 * pricing["output"]
        )

# Aggregating cost across a multi-turn agent run
def total_run_cost(llm_calls: list[dict]) -> float:
    return sum(
        RequestCost(
            model=call["model"],
            input_tokens=call["input_tokens"],
            output_tokens=call["output_tokens"],
        ).total_usd
        for call in llm_calls
    )
```

### Budget alerts

```python
COST_ALERT_THRESHOLD_USD = 0.50  # alert if a single request exceeds $0.50

def check_cost_alert(cost_usd: float, correlation_id: str):
    if cost_usd > COST_ALERT_THRESHOLD_USD:
        logger.warning("high_cost_request", extra={
            "correlation_id": correlation_id,
            "cost_usd": cost_usd,
            "threshold_usd": COST_ALERT_THRESHOLD_USD,
        })
```

---

## 3. Tool-Fail Rate

The fraction of tool calls that return an error. A high tool-fail rate indicates flaky external services, bad LLM argument generation, or authorization issues.

```python
from dataclasses import dataclass, field
from threading import Lock

@dataclass
class ToolMetrics:
    _totals: dict[str, int] = field(default_factory=dict)
    _errors: dict[str, int] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock)

    def record(self, tool_name: str, success: bool):
        with self._lock:
            self._totals[tool_name] = self._totals.get(tool_name, 0) + 1
            if not success:
                self._errors[tool_name] = self._errors.get(tool_name, 0) + 1

    def fail_rate(self, tool_name: str) -> float:
        total = self._totals.get(tool_name, 0)
        if total == 0:
            return 0.0
        return self._errors.get(tool_name, 0) / total

    def overall_fail_rate(self) -> float:
        total = sum(self._totals.values())
        errors = sum(self._errors.values())
        return errors / total if total else 0.0

    def report(self) -> dict:
        return {
            name: {"total": self._totals[name], "fail_rate": self.fail_rate(name)}
            for name in self._totals
        }

tool_metrics = ToolMetrics()

# Usage in the tool execution wrapper
def tracked_tool_execute(tool_name: str, args: dict, context) -> dict:
    result = authorized_tool_execute(tool_name, args, context)
    success = "error" not in result
    tool_metrics.record(tool_name, success)
    return result
```

---

## 4. Abstention Rate

The fraction of requests where the model declined to answer. Too low = hallucination risk. Too high = the corpus doesn't cover user needs.

```python
@dataclass
class AbstentionTracker:
    _total: int = 0
    _abstained: int = 0
    _lock: Lock = field(default_factory=Lock)

    def record(self, abstained: bool):
        with self._lock:
            self._total += 1
            if abstained:
                self._abstained += 1

    @property
    def rate(self) -> float:
        return self._abstained / self._total if self._total else 0.0

abstention_tracker = AbstentionTracker()
```

### Interpreting abstention rate

| Rate | Signal |
|------|--------|
| `< 5%` | Healthy — model rarely lacks evidence |
| `5–15%` | Monitor — may indicate gaps in corpus |
| `15–30%` | Concerning — corpus coverage is poor |
| `> 30%` | Critical — users are asking out-of-scope questions or corpus is missing key content |

---

## Metrics Dashboard

### Prometheus + Grafana (production standard)

```python
from prometheus_client import Counter, Histogram, Gauge, start_http_server

# Latency histogram (auto-computes p50, p95, p99)
REQUEST_LATENCY = Histogram(
    "ai_request_duration_seconds",
    "End-to-end request latency",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
)

# Cost counter
REQUEST_COST = Counter(
    "ai_request_cost_usd_total",
    "Cumulative LLM spend in USD",
)

# Tool error rate
TOOL_ERRORS = Counter(
    "ai_tool_errors_total",
    "Total tool call errors",
    labelnames=["tool_name"],
)

TOOL_CALLS = Counter(
    "ai_tool_calls_total",
    "Total tool calls",
    labelnames=["tool_name"],
)

# Abstention rate (use Gauge for current rate, Counter for raw counts)
ABSTENTIONS = Counter("ai_abstentions_total", "Total abstained responses")
RESPONSES = Counter("ai_responses_total", "Total responses")

# Expose metrics endpoint
start_http_server(8001)

# Usage
def instrumented_handle(question: str) -> dict:
    with REQUEST_LATENCY.time():
        result = run_pipeline(question)

    RESPONSES.inc()
    if result.get("abstained"):
        ABSTENTIONS.inc()

    return result
```

### Grafana dashboard panels

| Panel | Query | Alert threshold |
|-------|-------|----------------|
| p95 latency | `histogram_quantile(0.95, rate(ai_request_duration_seconds_bucket[5m]))` | > 5s |
| Cost per hour | `rate(ai_request_cost_usd_total[1h]) * 3600` | > $50/hr |
| Tool fail rate | `rate(ai_tool_errors_total[5m]) / rate(ai_tool_calls_total[5m])` | > 5% |
| Abstention rate | `rate(ai_abstentions_total[5m]) / rate(ai_responses_total[5m])` | > 20% |

---

## Metrics Alert Thresholds Reference

| Metric | Green | Yellow | Red |
|--------|-------|--------|-----|
| p95 latency | < 3s | 3–8s | > 8s |
| Cost per request | < $0.05 | $0.05–$0.20 | > $0.20 |
| Tool-fail rate | < 2% | 2–10% | > 10% |
| Abstention rate | 2–10% | 10–25% | > 25% or < 1% |

---

## Further Reading

- [Prometheus — Python client](https://github.com/prometheus/client_python)
- [Grafana — LLM observability dashboards](https://grafana.com/grafana/dashboards/)
- [Langfuse — Metrics and analytics](https://langfuse.com/docs/analytics)
