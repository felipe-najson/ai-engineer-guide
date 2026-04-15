# Explicit State: State Object Design, Persistence, and Versioning

In a deterministic workflow, state is not scattered across local variables or implicit in the conversation history — it lives in a single, typed, versioned object that is passed between nodes. Explicit state is what makes a multi-step workflow inspectable, resumable, and debuggable.

---

## Why Explicit State

Consider the alternative: implicit state scattered across local variables inside a loop.

```python
# Implicit state — anti-pattern
def run_research(topic):
    search_results = search_web(topic)              # state lives here
    extracted = extract_facts(search_results)       # and here
    draft = write_draft(extracted)                  # and here
    reviewed = review_draft(draft)                  # and here
    return reviewed
```

Problems:
- If `write_draft` fails, you lose all prior results — retry must restart from the beginning.
- You cannot inspect intermediate state without adding print statements.
- You cannot resume a partially-completed run.
- Adding a new step requires modifying the function, risking regressions.

With explicit state, every step reads from and writes to a shared typed object:

```python
# Explicit state — correct pattern
state = ResearchState(topic=topic, status="pending")
state = retrieve_node(state)    # populates state.retrieved_chunks
state = extract_node(state)     # populates state.extracted_facts
state = write_node(state)       # populates state.draft
state = review_node(state)      # populates state.final_report
```

---

## Designing the State Object

The state object is the single source of truth for the entire workflow run. Design it to hold:

1. **Input**: the original task parameters — never mutate these.
2. **Intermediate results**: outputs of each node, accumulated as the workflow progresses.
3. **Control metadata**: current status, which node ran last, error information.
4. **Execution metadata**: timestamps, token counts, correlation IDs.

### State object for the Chapter 5 research workflow

```python
from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime

class WorkflowStatus(str, Enum):
    pending    = "pending"
    retrieving = "retrieving"
    extracting = "extracting"
    writing    = "writing"
    reviewing  = "reviewing"
    completed  = "completed"
    failed     = "failed"

class SourceDocument(BaseModel):
    doc_id: str
    path: str
    content: str
    similarity_score: float

class ResearchState(BaseModel):
    # ── Input (immutable after initialization) ──────────────────
    run_id: str
    topic: str
    correlation_id: str

    # ── Control ─────────────────────────────────────────────────
    status: WorkflowStatus = WorkflowStatus.pending
    current_node: str = "start"
    error: str | None = None
    retry_count: int = 0

    # ── Intermediate results (populated by nodes) ────────────────
    retrieved_chunks: list[SourceDocument] = Field(default_factory=list)
    extracted_facts: list[str] = Field(default_factory=list)
    draft: str | None = None
    review_feedback: str | None = None
    final_report: str | None = None

    # ── Execution metadata ───────────────────────────────────────
    started_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    completed_at: str | None = None
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    node_durations_ms: dict[str, float] = Field(default_factory=dict)

    # ── Workflow trace (for the API response) ───────────────────
    trace: list[str] = Field(default_factory=list)

    def transition(self, new_status: WorkflowStatus, node: str) -> "ResearchState":
        """Return a new state copy with updated status and trace."""
        updated = self.model_copy(deep=True)
        updated.status = new_status
        updated.current_node = node
        updated.trace.append(node)
        return updated
```

### Key design rules

| Rule | Rationale |
|------|-----------|
| Use Pydantic `BaseModel` | Type safety, serialization, and validation are free |
| Never mutate the state in-place inside a node | Immutable updates make state history trivial to track |
| Store the original input permanently | Enables debugging and replay |
| Use an enum for `status` | Safe transitions, easy testing, readable logs |
| Include `trace` as a list of visited nodes | Directly maps to the `workflow_trace` field in the API response |

---

## Node Signature Convention

Every node in the workflow takes the current state and returns an updated state copy — nothing else.

```python
from typing import Callable

NodeFn = Callable[[ResearchState], ResearchState]

def retrieve_node(state: ResearchState) -> ResearchState:
    state = state.transition(WorkflowStatus.retrieving, "retrieving")
    # ... retrieve chunks ...
    updated = state.model_copy(deep=True)
    updated.retrieved_chunks = chunks
    updated.total_input_tokens += token_usage.input
    return updated

def extract_node(state: ResearchState) -> ResearchState:
    state = state.transition(WorkflowStatus.extracting, "extracting")
    # ... extract facts ...
    updated = state.model_copy(deep=True)
    updated.extracted_facts = facts
    return updated
```

This convention makes nodes:
- **Pure functions** (no side effects beyond returning state) — easy to unit test.
- **Composable** — any node can be swapped without touching other nodes.
- **Loggable** — the state diff between input and output captures exactly what changed.

---

## State Persistence

Persisting state between nodes enables:
- **Resumability**: if the workflow crashes mid-run, restart from the last saved checkpoint.
- **Observability**: inspect live workflow state in a dashboard.
- **Audit trail**: full history of what every run produced.

### Simple checkpoint with Redis

```python
import redis
import json

_cache = redis.Redis(decode_responses=True)
CHECKPOINT_TTL = 3600  # 1 hour

def save_checkpoint(state: ResearchState):
    key = f"workflow:{state.run_id}"
    _cache.setex(key, CHECKPOINT_TTL, state.model_dump_json())

def load_checkpoint(run_id: str) -> ResearchState | None:
    key = f"workflow:{run_id}"
    raw = _cache.get(key)
    if raw:
        return ResearchState.model_validate_json(raw)
    return None
```

### Checkpoint in the workflow loop

```python
def run_workflow(state: ResearchState) -> ResearchState:
    nodes: list[tuple[str, NodeFn]] = [
        ("retrieving", retrieve_node),
        ("extracting", extract_node),
        ("writing",    write_node),
        ("reviewing",  review_node),
    ]

    for node_name, node_fn in nodes:
        if node_name in state.trace:
            continue  # already completed — skip on resume

        state = node_fn(state)
        save_checkpoint(state)  # persist after every node

        if state.status == WorkflowStatus.failed:
            break

    return state
```

### Resuming a failed run

```python
def run_or_resume(run_id: str, topic: str) -> ResearchState:
    state = load_checkpoint(run_id)

    if state is None:
        state = ResearchState(
            run_id=run_id,
            topic=topic,
            correlation_id=generate_correlation_id(),
        )

    return run_workflow(state)
```

---

## State Versioning

As your workflow evolves, the state schema will change. Use a `schema_version` field to handle migrations gracefully:

```python
class ResearchState(BaseModel):
    schema_version: int = 2   # bump when breaking fields are added/removed
    # ... rest of fields ...
```

### Migration pattern

```python
def migrate_state(raw: dict) -> ResearchState:
    version = raw.get("schema_version", 1)

    if version == 1:
        # v1 → v2: rename "sources" to "retrieved_chunks"
        raw["retrieved_chunks"] = raw.pop("sources", [])
        raw["schema_version"] = 2

    return ResearchState(**raw)
```

### Version-aware loading

```python
def load_checkpoint(run_id: str) -> ResearchState | None:
    raw_json = _cache.get(f"workflow:{run_id}")
    if not raw_json:
        return None
    raw = json.loads(raw_json)
    return migrate_state(raw)
```

---

## State in the API Response

The Chapter 5 project requires returning `workflow_trace` in the response. It maps directly from `state.trace`:

```python
from pydantic import BaseModel

class ResearchResponse(BaseModel):
    final_report: str
    workflow_trace: list[str]  # e.g. ["retrieving", "extracting", "writing", "reviewing"]

def to_response(state: ResearchState) -> ResearchResponse:
    if state.status != WorkflowStatus.completed or not state.final_report:
        raise ValueError(f"Workflow did not complete successfully. Status: {state.status}")

    return ResearchResponse(
        final_report=state.final_report,
        workflow_trace=state.trace,
    )
```

---

## Further Reading

- [LangGraph — State management](https://langchain-ai.github.io/langgraph/concepts/low_level/#state)
- [Pydantic — Model copying and immutability](https://docs.pydantic.dev/latest/concepts/models/#model-copy)
- [XState — State machine concepts](https://xstate.js.org/docs/guides/states.html)
