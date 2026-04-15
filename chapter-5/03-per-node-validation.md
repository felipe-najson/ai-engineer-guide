# Per-Node Validation: Schemas Per Stage and Quality Per Step

A state machine can only guarantee reliable output if each node validates both what it receives and what it produces before passing control to the next node. Per-node validation is the mechanism that stops errors at their source instead of letting them propagate silently through the entire pipeline.

---

## Why Validate at Every Node

In a sequential workflow without per-node checks:

```
retrieve → extract → write → review
              ↑
    extract receives empty chunks (retrieval silently failed)
    extract "succeeds" with empty facts
    write produces a hallucinated report from empty input
    review "approves" garbage
    user receives confident nonsense
```

With per-node validation, the problem is caught at the source:

```
retrieve → [VALIDATION FAILS: 0 chunks returned] → stop, retry, or escalate
```

---

## Two Validation Moments Per Node

Each node should validate:

1. **Entry validation** — check the incoming state before running the node's logic.
2. **Exit validation** — check the state produced by the node before transitioning.

```python
def retrieve_node(state: ResearchState) -> ResearchState:
    # 1. Entry validation
    validate_retrieve_entry(state)

    # 2. Node logic
    chunks = vector_store.search(state.topic, top_k=5)

    # 3. Exit validation
    updated = state.model_copy(deep=True)
    updated.retrieved_chunks = chunks
    validate_retrieve_exit(updated)

    return updated.transition(WorkflowStatus.extracting, "retrieving")
```

---

## Defining Per-Node Schemas

Use Pydantic to express the exact preconditions and postconditions of each node.

### Entry schema: what the node requires

```python
from pydantic import BaseModel, field_validator

class RetrieveEntry(BaseModel):
    topic: str

    @field_validator("topic")
    @classmethod
    def topic_not_empty(cls, v: str) -> str:
        if not v or len(v.strip()) < 3:
            raise ValueError("topic must be at least 3 characters")
        return v.strip()

class ExtractEntry(BaseModel):
    retrieved_chunks: list

    @field_validator("retrieved_chunks")
    @classmethod
    def has_chunks(cls, v: list) -> list:
        if not v:
            raise ValueError("extract_node requires at least one retrieved chunk")
        return v

class WriteEntry(BaseModel):
    extracted_facts: list[str]

    @field_validator("extracted_facts")
    @classmethod
    def has_facts(cls, v: list[str]) -> list[str]:
        if len(v) < 2:
            raise ValueError("write_node requires at least 2 extracted facts")
        return v

class ReviewEntry(BaseModel):
    draft: str | None

    @field_validator("draft")
    @classmethod
    def draft_exists(cls, v: str | None) -> str:
        if not v or len(v.strip()) < 100:
            raise ValueError("review_node requires a draft of at least 100 characters")
        return v
```

### Exit schema: what the node must produce

```python
class RetrieveExit(BaseModel):
    retrieved_chunks: list

    @field_validator("retrieved_chunks")
    @classmethod
    def has_results(cls, v: list) -> list:
        if not v:
            raise ValueError("Retrieval returned no chunks")
        return v

class ExtractExit(BaseModel):
    extracted_facts: list[str]

    @field_validator("extracted_facts")
    @classmethod
    def min_facts(cls, v: list[str]) -> list[str]:
        if len(v) < 1:
            raise ValueError("Extraction produced no facts")
        return v

class WriteExit(BaseModel):
    draft: str | None

    @field_validator("draft")
    @classmethod
    def draft_is_substantive(cls, v: str | None) -> str:
        if not v or len(v.strip()) < 200:
            raise ValueError("Draft is too short to be a valid report section")
        return v

class ReviewExit(BaseModel):
    final_report: str | None
    review_feedback: str | None

    @field_validator("final_report")
    @classmethod
    def report_exists(cls, v: str | None) -> str:
        if not v or len(v.strip()) < 200:
            raise ValueError("Final report is missing or too short")
        return v
```

---

## Validation Functions Per Node

```python
from pydantic import ValidationError

class NodeValidationError(Exception):
    def __init__(self, node: str, phase: str, detail: str):
        self.node = node
        self.phase = phase
        self.detail = detail
        super().__init__(f"[{node}] {phase} validation failed: {detail}")

def validate_entry(node: str, schema: type[BaseModel], state: ResearchState):
    try:
        schema(**state.model_dump())
    except ValidationError as e:
        raise NodeValidationError(node, "entry", str(e))

def validate_exit(node: str, schema: type[BaseModel], state: ResearchState):
    try:
        schema(**state.model_dump())
    except ValidationError as e:
        raise NodeValidationError(node, "exit", str(e))
```

---

## Applying Validation in Each Node

```python
def retrieve_node(state: ResearchState) -> ResearchState:
    validate_entry("retrieve", RetrieveEntry, state)

    chunks = vector_store.search(state.topic, top_k=5, threshold=0.65)

    updated = state.model_copy(deep=True)
    updated.retrieved_chunks = chunks

    validate_exit("retrieve", RetrieveExit, updated)

    return updated.transition(WorkflowStatus.extracting, "retrieving")


def extract_node(state: ResearchState) -> ResearchState:
    validate_entry("extract", ExtractEntry, state)

    context = "\n\n".join(c.content for c in state.retrieved_chunks)
    facts = extract_facts_from_context(context)

    updated = state.model_copy(deep=True)
    updated.extracted_facts = facts

    validate_exit("extract", ExtractExit, updated)

    return updated.transition(WorkflowStatus.writing, "extracting")


def write_node(state: ResearchState) -> ResearchState:
    validate_entry("write", WriteEntry, state)

    draft = generate_draft(state.extracted_facts, state.topic)

    updated = state.model_copy(deep=True)
    updated.draft = draft

    validate_exit("write", WriteExit, updated)

    return updated.transition(WorkflowStatus.reviewing, "writing")


def review_node(state: ResearchState) -> ResearchState:
    validate_entry("review", ReviewEntry, state)

    final_report, feedback = review_draft(state.draft, state.topic)

    updated = state.model_copy(deep=True)
    updated.final_report = final_report
    updated.review_feedback = feedback

    validate_exit("review", ReviewExit, updated)

    updated = updated.transition(WorkflowStatus.completed, "reviewing")
    updated.completed_at = datetime.utcnow().isoformat()
    return updated
```

---

## Quality Gates: LLM-Based Quality Checks at Exits

Beyond structural validation (schema checks), you can add a **quality gate** — an LLM-based check that evaluates the semantic quality of a node's output before passing it forward.

```python
from pydantic import BaseModel

class QualityGateResult(BaseModel):
    passes: bool
    score: float     # 0.0 to 1.0
    feedback: str

QUALITY_GATE_PROMPT = """
Evaluate the following content for quality.
Score 1.0 = excellent, meets all criteria.
Score 0.5 = acceptable but has issues.
Score 0.0 = poor, does not meet criteria.
Criteria: {criteria}

Return JSON: passes (bool, true if score >= 0.7), score (float), feedback (string).
"""

def quality_gate(
    content: str,
    criteria: str,
    min_score: float = 0.7,
) -> QualityGateResult:
    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[
            {"role": "system", "content": QUALITY_GATE_PROMPT.format(criteria=criteria)},
            {"role": "user",   "content": content},
        ],
        response_format=QualityGateResult,
    )
    return response.choices[0].message.parsed

# Apply in write_node exit:
def write_node(state: ResearchState) -> ResearchState:
    validate_entry("write", WriteEntry, state)

    draft = generate_draft(state.extracted_facts, state.topic)

    # Structural validation
    updated = state.model_copy(deep=True)
    updated.draft = draft
    validate_exit("write", WriteExit, updated)

    # Quality gate (semantic)
    gate = quality_gate(
        content=draft,
        criteria="The draft is coherent, factual, and covers the topic comprehensively.",
    )
    if not gate.passes:
        raise NodeValidationError(
            "write", "quality_gate",
            f"Draft quality score {gate.score:.2f} below threshold. Feedback: {gate.feedback}"
        )

    return updated.transition(WorkflowStatus.reviewing, "writing")
```

---

## Validation vs Quality Gates: When to Use Each

| Type | Mechanism | Cost | Use for |
|------|-----------|------|---------|
| Schema validation | Pydantic (synchronous) | Free | Required fields, types, lengths |
| Business rule validation | Python logic | Free | Cross-field constraints, domain rules |
| LLM quality gate | LLM call | Token cost | Semantic quality, coherence, completeness |

Run schema and business rule validation always. Reserve LLM quality gates for nodes where output quality is critical and hard to check programmatically (drafting, summarization, extraction).

---

## Validation Error Handling

When a node's validation fails, raise `NodeValidationError` and let the workflow's recovery layer handle it (see `05-recovery.md`):

```python
def run_workflow(state: ResearchState) -> ResearchState:
    nodes = [
        ("retrieving", retrieve_node),
        ("extracting", extract_node),
        ("writing",    write_node),
        ("reviewing",  review_node),
    ]

    for node_name, node_fn in nodes:
        if node_name in state.trace:
            continue

        try:
            state = node_fn(state)
            save_checkpoint(state)
        except NodeValidationError as e:
            updated = state.model_copy(deep=True)
            updated.status = WorkflowStatus.failed
            updated.error = str(e)
            save_checkpoint(updated)
            return updated

    return state
```

---

## Further Reading

- [Pydantic — Validators](https://docs.pydantic.dev/latest/concepts/validators/)
- [LangGraph — Node conditions](https://langchain-ai.github.io/langgraph/concepts/low_level/#nodes)
- [Chapter 5 — Recovery: per-node retries](./05-recovery.md)
