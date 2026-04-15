# Stop Conditions: Max Steps, Lack-of-Progress Detection, and Quality Gates

A state machine needs explicit conditions that halt execution — not just a hope that the workflow will eventually finish. Stop conditions are the safety rails that prevent infinite loops, runaway costs, and the delivery of low-quality output to users.

---

## The Three Categories of Stop Conditions

| Category | What it detects | Response |
|----------|----------------|----------|
| **Hard limits** | Maximum resource consumption | Halt immediately |
| **Progress detection** | Stall, cycle, or repeated failure | Halt or escalate |
| **Quality gates** | Output below acceptable threshold | Retry, re-route, or halt |

All three must be checked after every node transition — not just at the end.

---

## Category 1: Hard Limits

### Max steps

Cap the total number of node executions across the entire run. This prevents both infinite loops and genuinely unbounded workflows.

```python
from dataclasses import dataclass, field

@dataclass
class WorkflowLimits:
    max_steps: int = 20
    max_retries_per_node: int = 3
    max_total_input_tokens: int = 100_000
    max_total_output_tokens: int = 20_000
    max_cost_usd: float = 2.00
    max_wall_clock_seconds: float = 300.0   # 5 minutes

@dataclass
class WorkflowMetrics:
    steps_executed: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    start_time: float = field(default_factory=lambda: __import__("time").monotonic())

    @property
    def elapsed_seconds(self) -> float:
        return __import__("time").monotonic() - self.start_time

    @property
    def total_cost_usd(self) -> float:
        return (
            self.total_input_tokens / 1_000_000 * 2.50 +
            self.total_output_tokens / 1_000_000 * 10.00
        )

    def check_hard_limits(self, limits: WorkflowLimits) -> str | None:
        """Returns reason string if a limit is violated, else None."""
        if self.steps_executed >= limits.max_steps:
            return f"max_steps ({limits.max_steps}) reached"
        if self.total_input_tokens > limits.max_total_input_tokens:
            return f"input token budget exceeded ({self.total_input_tokens})"
        if self.total_output_tokens > limits.max_total_output_tokens:
            return f"output token budget exceeded ({self.total_output_tokens})"
        if self.total_cost_usd > limits.max_cost_usd:
            return f"cost budget exceeded (${self.total_cost_usd:.4f})"
        if self.elapsed_seconds > limits.max_wall_clock_seconds:
            return f"wall clock timeout ({self.elapsed_seconds:.1f}s)"
        return None
```

---

## Category 2: Lack-of-Progress Detection

### Repeated node execution (cycle detection)

In a graph where nodes can loop back (e.g. retry after failed review), detect when the same node has been visited too many times:

```python
from collections import Counter

def detect_cycles(trace: list[str], node: str, max_visits: int = 3) -> bool:
    visits = Counter(trace)
    return visits[node] >= max_visits
```

### Repeated failure without improvement

Track consecutive failures at a node. If a node has failed the same number of times with the same error, it is not making progress:

```python
@dataclass
class NodeRetryTracker:
    _counts: dict[str, int] = field(default_factory=dict)
    _last_errors: dict[str, str] = field(default_factory=dict)

    def record_failure(self, node: str, error: str):
        self._counts[node] = self._counts.get(node, 0) + 1
        self._last_errors[node] = error

    def is_stalled(self, node: str, max_retries: int = 3) -> bool:
        return self._counts.get(node, 0) >= max_retries

    def get_retry_count(self, node: str) -> int:
        return self._counts.get(node, 0)
```

### State hash comparison (no-change detection)

If the state entering a node is identical to the state that exited it, the node accomplished nothing:

```python
import hashlib, json

def state_fingerprint(state: ResearchState) -> str:
    # Hash only the fields that nodes are expected to change
    relevant = {
        "retrieved_chunks": [c.doc_id for c in state.retrieved_chunks],
        "extracted_facts": state.extracted_facts,
        "draft": state.draft,
        "final_report": state.final_report,
    }
    return hashlib.md5(json.dumps(relevant, sort_keys=True).encode()).hexdigest()

def check_no_progress(state_before: ResearchState, state_after: ResearchState) -> bool:
    return state_fingerprint(state_before) == state_fingerprint(state_after)
```

---

## Category 3: Quality Gates as Stop Conditions

Quality gates (introduced in `03-per-node-validation.md`) become stop conditions when they fail repeatedly without improvement.

```python
class QualityGateStopCondition:
    def __init__(self, node: str, min_score: float = 0.7, max_attempts: int = 2):
        self.node = node
        self.min_score = min_score
        self.max_attempts = max_attempts
        self._scores: list[float] = []

    def record_score(self, score: float):
        self._scores.append(score)

    def should_stop(self) -> bool:
        if len(self._scores) < self.max_attempts:
            return False
        # Stop if the last N attempts are all below minimum and not improving
        recent = self._scores[-self.max_attempts:]
        return all(s < self.min_score for s in recent)

    def is_improving(self) -> bool:
        if len(self._scores) < 2:
            return True
        return self._scores[-1] > self._scores[-2]
```

---

## Composing All Stop Conditions in the Workflow Loop

```python
import time
from typing import Callable

NodeFn = Callable[[ResearchState], ResearchState]

def run_workflow_with_stops(
    initial_state: ResearchState,
    node_sequence: list[tuple[str, NodeFn]],
    limits: WorkflowLimits | None = None,
) -> ResearchState:

    limits = limits or WorkflowLimits()
    metrics = WorkflowMetrics()
    retry_tracker = NodeRetryTracker()
    state = initial_state

    for node_name, node_fn in node_sequence:
        # Skip already-completed nodes (for resume)
        if node_name in state.trace:
            continue

        while True:  # retry loop for this node
            metrics.steps_executed += 1

            # Hard limit check — before executing
            violation = metrics.check_hard_limits(limits)
            if violation:
                return _halt(state, f"hard_limit: {violation}")

            # Cycle detection
            if detect_cycles(state.trace, node_name, max_visits=limits.max_retries_per_node):
                return _halt(state, f"cycle: node '{node_name}' visited too many times")

            # Execute node
            fp_before = state_fingerprint(state)
            try:
                state = node_fn(state)
            except NodeValidationError as e:
                retry_tracker.record_failure(node_name, str(e))
                if retry_tracker.is_stalled(node_name, limits.max_retries_per_node):
                    return _halt(state, f"stalled: node '{node_name}' failed {retry_tracker.get_retry_count(node_name)} times")
                continue  # retry this node

            # No-progress detection
            if check_no_progress_by_fp(fp_before, state_fingerprint(state)):
                return _halt(state, f"no_progress: node '{node_name}' produced no change")

            save_checkpoint(state)
            break  # node succeeded, move to next

    final = state.model_copy(deep=True)
    final.status = WorkflowStatus.completed
    final.completed_at = datetime.utcnow().isoformat()
    return final


def _halt(state: ResearchState, reason: str) -> ResearchState:
    halted = state.model_copy(deep=True)
    halted.status = WorkflowStatus.failed
    halted.error = reason
    save_checkpoint(halted)
    return halted


def check_no_progress_by_fp(fp_before: str, fp_after: str) -> bool:
    return fp_before == fp_after
```

---

## Stop Condition Decision Reference

| Condition | Check moment | Action on trigger |
|-----------|-------------|-------------------|
| `max_steps` | Before each node execution | Halt, return partial result |
| Token budget | After each LLM call | Halt, return partial result |
| Cost budget | After each LLM call | Halt, return partial result |
| Wall clock timeout | Before each node execution | Halt, return partial result |
| Cycle (node visited N times) | Before each node execution | Halt or escalate |
| Stalled (N consecutive failures) | After each node failure | Halt or escalate to human |
| No-progress (state unchanged) | After each node execution | Halt or escalate |
| Quality gate failure | At node exit | Retry node, then halt |

---

## Default Thresholds Reference

| Condition | Conservative default | Raise when |
|-----------|---------------------|------------|
| `max_steps` | 15 | Legitimate workflows regularly hit the limit |
| `max_retries_per_node` | 3 | Transient failures are common (flaky APIs) |
| `max_cost_usd` | $1.00 | Task complexity increases |
| `max_wall_clock_seconds` | 120s | Pipeline includes slow external services |
| Quality gate `min_score` | 0.70 | Users report low-quality output |

---

## Further Reading

- [LangGraph — Conditional edges and stopping](https://langchain-ai.github.io/langgraph/concepts/low_level/#conditional-edges)
- [Chapter 4 — Orchestration: stop conditions in tool calling loops](../chapter-4/05-orchestration.md)
- [Chapter 5 — Recovery: what happens after a stop](./05-recovery.md)
