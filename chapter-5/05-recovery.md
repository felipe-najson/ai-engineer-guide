# Recovery: Per-Node Retries, Fallbacks, and Manual Review Paths

When a node in a workflow fails, the system has three options: retry the node, fall back to an alternative strategy, or escalate to a human for manual review. Designing explicit recovery paths for every failure mode is what separates a prototype from a production workflow.

---

## Recovery Decision Tree

```
Node fails (NodeValidationError or execution error)
        │
        ▼
Is the error transient? (network, rate limit, timeout)
  ├── Yes → retry with backoff
  │           ├── Succeeds → continue
  │           └── Max retries reached → fall through
  │
  └── No (bad LLM output, quality gate failure)
        │
        ▼
Is there an alternative strategy for this node?
  ├── Yes → try alternative (different prompt, smaller scope, different model)
  │           ├── Succeeds → continue
  │           └── Fails → fall through
  │
  └── No / Alternative also failed
        │
        ▼
Can a partial result be returned?
  ├── Yes → return partial result with caveat
  └── No
        │
        ▼
Escalate to manual review
```

---

## Per-Node Retry Logic

Each node has its own retry budget — independent of other nodes. This prevents a flaky retrieval step from consuming retries intended for the writing step.

```python
import time, random
from dataclasses import dataclass, field

@dataclass
class NodeRetryConfig:
    max_attempts: int = 3
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0
    retryable_errors: tuple = (TimeoutError, ConnectionError)

NODE_RETRY_CONFIGS: dict[str, NodeRetryConfig] = {
    "retrieving": NodeRetryConfig(max_attempts=3, base_delay_s=1.0),
    "extracting": NodeRetryConfig(max_attempts=2, base_delay_s=0.5),
    "writing":    NodeRetryConfig(max_attempts=2, base_delay_s=1.0),
    "reviewing":  NodeRetryConfig(max_attempts=2, base_delay_s=0.5),
}

def retry_node(
    node_name: str,
    node_fn: callable,
    state: ResearchState,
    config: NodeRetryConfig | None = None,
) -> ResearchState:
    config = config or NODE_RETRY_CONFIGS.get(node_name, NodeRetryConfig())
    last_error = None

    for attempt in range(config.max_attempts):
        try:
            return node_fn(state)
        except config.retryable_errors as e:
            last_error = e
            if attempt < config.max_attempts - 1:
                delay = min(
                    config.base_delay_s * (2 ** attempt) + random.uniform(0, 0.5),
                    config.max_delay_s
                )
                time.sleep(delay)
        except NodeValidationError:
            raise   # non-retryable — let the caller handle it

    raise RuntimeError(f"Node '{node_name}' exhausted {config.max_attempts} retries: {last_error}")
```

---

## Node-Level Fallback Strategies

When a node fails its validation or exhausts retries, a fallback strategy provides an alternative path.

### Fallback 1: Retry with a different prompt / temperature

If the writing node produces a draft that is too short, retry with a more directive prompt:

```python
WRITE_PROMPT_FALLBACK = """
You are a technical writer. The previous attempt produced an inadequate draft.
Write a comprehensive, detailed report section of at least 400 words covering:
{topic}

Use all of the following facts — do not omit any:
{facts}

Structure with: Introduction, Key Findings, Details, and Conclusion.
"""

def write_node_with_fallback(state: ResearchState) -> ResearchState:
    validate_entry("write", WriteEntry, state)

    # Attempt 1: standard prompt
    try:
        draft = generate_draft(state.extracted_facts, state.topic)
        updated = state.model_copy(deep=True)
        updated.draft = draft
        validate_exit("write", WriteExit, updated)
        return updated.transition(WorkflowStatus.reviewing, "writing")
    except NodeValidationError:
        pass

    # Fallback: more directive prompt
    facts_text = "\n".join(f"- {f}" for f in state.extracted_facts)
    draft = call_llm_with_prompt(
        WRITE_PROMPT_FALLBACK.format(topic=state.topic, facts=facts_text)
    )
    updated = state.model_copy(deep=True)
    updated.draft = draft
    updated.trace.append("writing_fallback")
    validate_exit("write", WriteExit, updated)
    return updated.transition(WorkflowStatus.reviewing, "writing")
```

### Fallback 2: Scope reduction

If retrieval fails to find enough chunks, narrow the query scope:

```python
def retrieve_node_with_fallback(state: ResearchState) -> ResearchState:
    validate_entry("retrieve", RetrieveEntry, state)

    # Attempt 1: full topic query
    chunks = vector_store.search(state.topic, top_k=5, threshold=0.65)

    if not chunks:
        # Fallback: split topic into keywords, search separately, merge
        keywords = state.topic.split()[:3]
        all_chunks = []
        for kw in keywords:
            all_chunks.extend(vector_store.search(kw, top_k=3, threshold=0.55))
        chunks = deduplicate_chunks(all_chunks)[:5]

    updated = state.model_copy(deep=True)
    updated.retrieved_chunks = chunks
    validate_exit("retrieve", RetrieveExit, updated)
    return updated.transition(WorkflowStatus.extracting, "retrieving")
```

### Fallback 3: Model downgrade / upgrade

Try a cheaper model first; if quality is insufficient, retry with a more capable model:

```python
def extract_node_with_model_fallback(state: ResearchState) -> ResearchState:
    validate_entry("extract", ExtractEntry, state)
    context = "\n".join(c.content for c in state.retrieved_chunks)

    for model in ["gpt-4o-mini", "gpt-4o"]:
        facts = extract_facts(context, model=model)
        updated = state.model_copy(deep=True)
        updated.extracted_facts = facts
        try:
            validate_exit("extract", ExtractExit, updated)
            return updated.transition(WorkflowStatus.writing, "extracting")
        except NodeValidationError:
            if model == "gpt-4o":
                raise   # last option — let it propagate

    raise NodeValidationError("extract", "exit", "All model fallbacks failed")
```

---

## Partial Result Return

When a workflow fails mid-run and cannot be recovered, returning what was completed is better than returning nothing — provided the partial result is clearly marked.

```python
def to_partial_response(state: ResearchState) -> dict:
    completed_nodes = set(state.trace)
    has_draft = "writing" in completed_nodes

    return {
        "partial": True,
        "completed_steps": state.trace,
        "failed_at": state.current_node,
        "error": state.error,
        "partial_report": state.draft if has_draft else None,
        "note": (
            "This response is incomplete due to a processing error. "
            "The partial draft is provided for reference only."
        ),
    }
```

---

## Manual Review Path

For high-stakes workflows (research reports, contracts, financial analysis), some failure modes should trigger a human review instead of an automatic fallback.

### When to escalate

- Quality gate score below a critical threshold (e.g. < 0.4).
- Node has failed N times with different errors (not a retryable pattern).
- The workflow involves irreversible actions.
- The final report contradicts key facts from retrieved sources.

### Implementation

```python
from pydantic import BaseModel

class ManualReviewTicket(BaseModel):
    run_id: str
    topic: str
    failed_node: str
    error: str
    partial_state_snapshot: dict
    priority: str   # "low", "medium", "high"
    created_at: str

def escalate_to_manual_review(
    state: ResearchState,
    reason: str,
    priority: str = "medium",
) -> ManualReviewTicket:
    ticket = ManualReviewTicket(
        run_id=state.run_id,
        topic=state.topic,
        failed_node=state.current_node,
        error=reason,
        partial_state_snapshot={
            "trace": state.trace,
            "extracted_facts_count": len(state.extracted_facts),
            "has_draft": state.draft is not None,
        },
        priority=priority,
        created_at=datetime.utcnow().isoformat(),
    )

    # Persist to a review queue (database, Slack, ticketing system)
    review_queue.enqueue(ticket)

    # Mark state as pending review — not failed
    updated = state.model_copy(deep=True)
    updated.status = WorkflowStatus.failed
    updated.error = f"Escalated for manual review: {reason}"
    save_checkpoint(updated)

    return ticket
```

### Triggering manual review in the workflow

```python
def run_workflow_with_recovery(
    state: ResearchState,
    limits: WorkflowLimits,
) -> ResearchState | ManualReviewTicket:

    CRITICAL_QUALITY_THRESHOLD = 0.4

    for node_name, node_fn in NODE_SEQUENCE:
        if node_name in state.trace:
            continue

        try:
            state = retry_node(node_name, node_fn, state)
            save_checkpoint(state)

        except NodeValidationError as e:
            # Check if quality was critically low
            if "quality_gate" in str(e) and "0." in str(e):
                # Parse score from error message
                score = float(str(e).split("score ")[1].split(" ")[0])
                if score < CRITICAL_QUALITY_THRESHOLD:
                    return escalate_to_manual_review(
                        state,
                        reason=str(e),
                        priority="high",
                    )

            # Non-critical failure: return partial result
            return _halt(state, str(e))

        except RuntimeError as e:
            # All retries exhausted
            return escalate_to_manual_review(state, reason=str(e), priority="medium")

    return state
```

---

## Recovery Strategy Reference

| Failure mode | Recovery strategy | Max attempts |
|-------------|------------------|-------------|
| Transient network/timeout | Retry with backoff | 3 |
| LLM output too short | Retry with directive prompt | 2 |
| Empty retrieval results | Fallback to keyword search | 1 |
| Low quality gate score | Retry with more capable model | 1 |
| Critically low quality | Manual review escalation | — |
| All retries + fallbacks failed | Partial result + manual review | — |

---

## Further Reading

- [Chapter 4 — Fallbacks: tool-level recovery](../chapter-4/07-fallbacks.md)
- [LangGraph — Error handling and retries](https://langchain-ai.github.io/langgraph/how-tos/subgraph-errors/)
- [AWS — Human-in-the-loop patterns](https://docs.aws.amazon.com/step-functions/latest/dg/concepts-human-review.html)
