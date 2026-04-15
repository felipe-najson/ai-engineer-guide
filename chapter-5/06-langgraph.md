# LangGraph: Nodes, Edges, Transitions, and Execution

LangGraph is a library built on top of LangChain that models agent workflows as **directed graphs** — nodes are processing steps, edges are transitions between them. It provides first-class support for state, cycles, conditional routing, persistence, and streaming, making it the recommended framework for implementing the deterministic workflows described in this chapter.

---

## Core Concepts

| Concept | Description |
|---------|-------------|
| **StateGraph** | The graph container; parameterized by a state type |
| **Node** | A function `(state) → state` — performs one step of the workflow |
| **Edge** | A directed connection from one node to the next |
| **Conditional edge** | A function that inspects state and returns the name of the next node to visit |
| **Checkpointer** | Persists state after every node — enables resume and time-travel |
| **Compiled graph** | The runnable version of the graph, produced by `graph.compile()` |

---

## Installation

```bash
pip install langgraph langchain-openai
```

---

## Minimal Example: Linear Workflow

The simplest graph runs nodes in a fixed sequence: A → B → C → END.

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

# 1. Define the state type
class ResearchState(TypedDict):
    topic: str
    retrieved_chunks: list
    extracted_facts: list[str]
    draft: str | None
    final_report: str | None
    trace: list[str]

# 2. Define nodes
def retrieve_node(state: ResearchState) -> ResearchState:
    chunks = vector_store.search(state["topic"], top_k=5)
    return {**state, "retrieved_chunks": chunks, "trace": state["trace"] + ["retrieving"]}

def extract_node(state: ResearchState) -> ResearchState:
    facts = extract_facts(state["retrieved_chunks"])
    return {**state, "extracted_facts": facts, "trace": state["trace"] + ["extracting"]}

def write_node(state: ResearchState) -> ResearchState:
    draft = generate_draft(state["extracted_facts"], state["topic"])
    return {**state, "draft": draft, "trace": state["trace"] + ["writing"]}

def review_node(state: ResearchState) -> ResearchState:
    report = review_and_finalize(state["draft"])
    return {**state, "final_report": report, "trace": state["trace"] + ["reviewing"]}

# 3. Build the graph
graph = StateGraph(ResearchState)

graph.add_node("retrieving", retrieve_node)
graph.add_node("extracting", extract_node)
graph.add_node("writing",    write_node)
graph.add_node("reviewing",  review_node)

graph.set_entry_point("retrieving")
graph.add_edge("retrieving", "extracting")
graph.add_edge("extracting", "writing")
graph.add_edge("writing",    "reviewing")
graph.add_edge("reviewing",  END)

# 4. Compile and run
app = graph.compile()

result = app.invoke({
    "topic": "quantum computing applications",
    "retrieved_chunks": [],
    "extracted_facts": [],
    "draft": None,
    "final_report": None,
    "trace": [],
})

print(result["final_report"])
print(result["trace"])  # ["retrieving", "extracting", "writing", "reviewing"]
```

---

## Using Pydantic State with LangGraph

For stronger typing and validation (recommended for production), use a Pydantic model as state. LangGraph supports this via `TypedDict` annotations or direct Pydantic models.

```python
from pydantic import BaseModel
from langgraph.graph import StateGraph, END

class ResearchState(BaseModel):
    topic: str
    retrieved_chunks: list = []
    extracted_facts: list[str] = []
    draft: str | None = None
    final_report: str | None = None
    trace: list[str] = []
    error: str | None = None

def retrieve_node(state: ResearchState) -> dict:
    # LangGraph merges the returned dict into the current state
    chunks = vector_store.search(state.topic, top_k=5)
    return {"retrieved_chunks": chunks, "trace": state.trace + ["retrieving"]}

graph = StateGraph(ResearchState)
# ... add nodes and edges as above ...
app = graph.compile()
```

**Note:** When nodes return a `dict`, LangGraph merges it into the existing state (shallow merge). When nodes return the full state type, it replaces the state. Use dict returns for partial updates — cleaner and less error-prone.

---

## Conditional Edges

Conditional edges route to different nodes based on the current state — enabling branching, loops, and recovery paths.

```python
from langgraph.graph import StateGraph, END

def should_retry_writing(state: ResearchState) -> str:
    """Return the name of the next node based on draft quality."""
    if state.get("draft") and len(state["draft"]) >= 200:
        return "reviewing"
    if state.get("write_attempts", 0) >= 2:
        return "failed"   # escalate after 2 attempts
    return "writing"      # retry

graph.add_node("writing", write_node)
graph.add_node("reviewing", review_node)
graph.add_node("failed", handle_failure_node)

graph.add_conditional_edges(
    "writing",                          # source node
    should_retry_writing,               # routing function
    {                                   # map return value → destination node
        "reviewing": "reviewing",
        "writing":   "writing",         # self-loop = retry
        "failed":    "failed",
    },
)
```

### Tracking retry count in state

```python
def write_node(state: ResearchState) -> dict:
    draft = generate_draft(state["extracted_facts"], state["topic"])
    return {
        "draft": draft,
        "write_attempts": state.get("write_attempts", 0) + 1,
        "trace": state["trace"] + ["writing"],
    }
```

---

## Cycles (Loops) in the Graph

LangGraph supports cycles natively. A cycle is simply an edge that points back to a previous node. Combined with a conditional edge that eventually routes to `END`, this implements the retry loop pattern:

```
writing ──→ [quality check] ──→ reviewing ──→ END
    ↑                │
    └─── retry ──────┘
```

```python
def route_after_review(state: dict) -> str:
    if state.get("review_passed"):
        return END
    if state.get("review_attempts", 0) >= 2:
        return "failed"
    return "writing"   # loop back and rewrite

graph.add_conditional_edges("reviewing", route_after_review, {
    END:       END,
    "writing": "writing",
    "failed":  "failed",
})
```

---

## Persistence with Checkpointers

LangGraph's checkpointer automatically saves state after every node. This enables:
- **Resume**: restart a failed run from the last successful node.
- **Time-travel**: step backwards through execution history.
- **Streaming**: observe state as it changes in real time.

### In-memory checkpointer (development)

```python
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)
```

### Postgres checkpointer (production)

```bash
pip install langgraph-checkpoint-postgres
```

```python
from langgraph.checkpoint.postgres import PostgresSaver
import psycopg

conn = psycopg.connect("postgresql://user:pass@localhost/db")
checkpointer = PostgresSaver(conn)
checkpointer.setup()   # creates the checkpoint table

app = graph.compile(checkpointer=checkpointer)
```

### Running with a thread_id (required for persistence)

```python
config = {"configurable": {"thread_id": "run_abc123"}}

# First run
result = app.invoke({"topic": "quantum computing", ...}, config=config)

# Resume after failure — LangGraph loads the last checkpoint automatically
result = app.invoke(None, config=config)
```

---

## Streaming Execution

Stream state updates as nodes complete — useful for long-running workflows where you want to show progress to the user.

```python
config = {"configurable": {"thread_id": "run_abc123"}}

for event in app.stream({"topic": "quantum computing", ...}, config=config):
    for node_name, state_update in event.items():
        print(f"Node '{node_name}' completed. Trace: {state_update.get('trace', [])}")
```

Output:
```
Node 'retrieving' completed. Trace: ['retrieving']
Node 'extracting' completed. Trace: ['retrieving', 'extracting']
Node 'writing' completed. Trace: ['retrieving', 'extracting', 'writing']
Node 'reviewing' completed. Trace: ['retrieving', 'extracting', 'writing', 'reviewing']
```

---

## Visualizing the Graph

LangGraph can render the graph as a Mermaid diagram or PNG — useful for documentation and debugging.

```python
# Mermaid (text)
print(app.get_graph().draw_mermaid())

# PNG (requires graphviz)
from IPython.display import Image
Image(app.get_graph().draw_mermaid_png())
```

Example Mermaid output for the research workflow:
```
graph TD
    __start__ --> retrieving
    retrieving --> extracting
    extracting --> writing
    writing --> reviewing
    writing --> failed
    reviewing --> writing
    reviewing --> __end__
    failed --> __end__
```

---

## Full Research Workflow in LangGraph

```python
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict

class ResearchState(TypedDict):
    topic: str
    retrieved_chunks: list
    extracted_facts: list[str]
    draft: str | None
    final_report: str | None
    review_passed: bool
    write_attempts: int
    trace: list[str]
    error: str | None

def retrieve_node(state: ResearchState) -> dict:
    chunks = vector_store.search(state["topic"], top_k=5, threshold=0.65)
    if not chunks:
        return {"error": "No relevant documents found.", "trace": state["trace"] + ["retrieving"]}
    return {"retrieved_chunks": chunks, "trace": state["trace"] + ["retrieving"]}

def extract_node(state: ResearchState) -> dict:
    facts = extract_facts(state["retrieved_chunks"])
    return {"extracted_facts": facts, "trace": state["trace"] + ["extracting"]}

def write_node(state: ResearchState) -> dict:
    draft = generate_draft(state["extracted_facts"], state["topic"])
    return {
        "draft": draft,
        "write_attempts": state.get("write_attempts", 0) + 1,
        "trace": state["trace"] + ["writing"],
    }

def review_node(state: ResearchState) -> dict:
    passed, report = review_draft(state["draft"])
    return {
        "final_report": report if passed else None,
        "review_passed": passed,
        "trace": state["trace"] + ["reviewing"],
    }

def failure_node(state: ResearchState) -> dict:
    return {"error": state.get("error", "Workflow failed after maximum retries.")}

# Routing functions
def route_retrieve(state: ResearchState) -> str:
    return "failed" if state.get("error") else "extracting"

def route_write(state: ResearchState) -> str:
    if state.get("write_attempts", 0) >= 3:
        return "failed"
    if state.get("draft") and len(state["draft"]) >= 200:
        return "reviewing"
    return "writing"

def route_review(state: ResearchState) -> str:
    if state.get("review_passed"):
        return END
    if state.get("write_attempts", 0) >= 3:
        return "failed"
    return "writing"

# Build graph
graph = StateGraph(ResearchState)
graph.add_node("retrieving", retrieve_node)
graph.add_node("extracting", extract_node)
graph.add_node("writing",    write_node)
graph.add_node("reviewing",  review_node)
graph.add_node("failed",     failure_node)

graph.set_entry_point("retrieving")
graph.add_conditional_edges("retrieving", route_retrieve, {"extracting": "extracting", "failed": "failed"})
graph.add_edge("extracting", "writing")
graph.add_conditional_edges("writing",   route_write,    {"reviewing": "reviewing", "writing": "writing", "failed": "failed"})
graph.add_conditional_edges("reviewing", route_review,   {END: END, "writing": "writing", "failed": "failed"})
graph.add_edge("failed", END)

app = graph.compile(checkpointer=MemorySaver())

# Run
config = {"configurable": {"thread_id": "research_001"}}
result = app.invoke({
    "topic": "vector database performance benchmarks",
    "retrieved_chunks": [],
    "extracted_facts": [],
    "draft": None,
    "final_report": None,
    "review_passed": False,
    "write_attempts": 0,
    "trace": [],
    "error": None,
}, config=config)

print(result["final_report"])
print(result["trace"])
```

---

## LangGraph vs Manual State Machine

| Feature | Manual (pure Python) | LangGraph |
|---------|---------------------|-----------|
| State persistence | Manual Redis/DB | Built-in checkpointers |
| Graph visualization | Manual / none | Built-in Mermaid/PNG |
| Streaming | Manual iterator | Built-in `stream()` |
| Time-travel / replay | Complex to implement | Built-in |
| Conditional edges | If/else in loop | `add_conditional_edges()` |
| Cycles | Manual loop + counter | Native graph cycles |
| Learning curve | Low | Medium |

Use LangGraph when you need persistence, streaming, or visual debugging. Use a manual state machine for simple linear workflows or when you want zero external dependencies.

---

## Further Reading

- [LangGraph documentation](https://langchain-ai.github.io/langgraph/)
- [LangGraph — Tutorials](https://langchain-ai.github.io/langgraph/tutorials/)
- [AI Agents Roadmap — Agent Architectures and ReAct](https://roadmap.sh/ai-agents)
- [DeepLearning.AI — AI Agents in LangGraph course](https://www.deeplearning.ai/short-courses/ai-agents-in-langgraph/)
