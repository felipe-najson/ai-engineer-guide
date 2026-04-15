# Routing: Strategy Decision — RAG vs Tools vs Direct Response

Not every question requires retrieval. Not every action requires an LLM. Routing is the decision layer that analyzes an incoming query and dispatches it to the most appropriate handler — reducing latency, cost, and failure rate by matching the query to the strategy best equipped to answer it.

---

## Why Routing Matters

Without routing, every query goes through the full RAG pipeline:

```
User: "What is 2 + 2?"
→ Embed query → Search vector store → Retrieve 5 chunks → Build prompt → LLM call
→ Answer: "4"
```

This wastes tokens, adds latency, and may return a worse answer than the model could produce directly. A router catches this and short-circuits to a direct LLM response.

Routing also prevents mismatches like:
- Sending a database query through the document retrieval pipeline.
- Sending a simple greeting through an expensive tool-calling loop.

---

## The Four Strategies

| Strategy | When to use | Example queries |
|----------|-------------|-----------------|
| **Direct response** | General knowledge, greetings, simple math, no domain context needed | "What is HTTP?", "Hello!", "Summarize this text" |
| **RAG** | Questions answerable from the document corpus | "What is our refund policy?", "How do I reset my password?" |
| **Tool call** | Requires live data or side effects | "What's the status of order #1234?", "Send a confirmation email" |
| **Clarification** | Ambiguous query that cannot be routed confidently | "Tell me more about it" (no prior context) |

---

## Implementing a Router

### LLM-based router (flexible, accurate)

```python
from pydantic import BaseModel
from enum import Enum
from openai import OpenAI

client = OpenAI()

class RouteEnum(str, Enum):
    rag = "rag"
    tool = "tool"
    direct = "direct"
    clarify = "clarify"

class RoutingDecision(BaseModel):
    route: RouteEnum
    reason: str
    confidence: float

ROUTER_PROMPT = """
You are a query router for a customer support AI system.
Classify the user's query into one of these strategies:

- "rag": The question can be answered from internal documentation
  (policies, FAQs, product descriptions, guides).
- "tool": The question requires real-time data or an action
  (order status, account details, sending emails, looking up live info).
- "direct": The question is general knowledge or conversational
  (greetings, general tech questions, math, summaries of provided text).
- "clarify": The query is too ambiguous to handle without more context.

Return JSON: route, reason, confidence (0–1).
"""

def route_query(question: str) -> RoutingDecision:
    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[
            {"role": "system", "content": ROUTER_PROMPT},
            {"role": "user",   "content": question},
        ],
        response_format=RoutingDecision,
    )
    return response.choices[0].message.parsed
```

### Embedding-based router (faster, lower cost)

Pre-compute centroids for each route category. Route by nearest centroid.

```python
import numpy as np

# Example training sentences per route
RAG_EXAMPLES = [
    "What is the refund policy?",
    "How do I cancel my subscription?",
    "What features are included in the Pro plan?",
]
TOOL_EXAMPLES = [
    "What is the status of my order?",
    "How many credits do I have left?",
    "Update my billing address.",
]
DIRECT_EXAMPLES = [
    "Hello, how are you?",
    "What is machine learning?",
    "Summarize this paragraph for me.",
]

def build_centroid(sentences: list[str]) -> np.ndarray:
    vecs = [np.array(embed(s)) for s in sentences]
    return np.mean(vecs, axis=0)

ROUTE_CENTROIDS = {
    "rag":    build_centroid(RAG_EXAMPLES),
    "tool":   build_centroid(TOOL_EXAMPLES),
    "direct": build_centroid(DIRECT_EXAMPLES),
}

def route_by_embedding(question: str, threshold: float = 0.6) -> str:
    qvec = np.array(embed(question))
    scores = {
        route: float(np.dot(qvec, c) / (np.linalg.norm(qvec) * np.linalg.norm(c)))
        for route, c in ROUTE_CENTROIDS.items()
    }
    best_route = max(scores, key=scores.get)
    best_score = scores[best_route]

    if best_score < threshold:
        return "clarify"
    return best_route
```

---

## Dispatching Based on Route

```python
async def dispatch(question: str, user_context: dict) -> dict:
    decision = route_query(question)

    match decision.route:
        case RouteEnum.rag:
            return await handle_rag(question, user_context)

        case RouteEnum.tool:
            return await handle_tool(question, user_context)

        case RouteEnum.direct:
            return await handle_direct(question)

        case RouteEnum.clarify:
            return {
                "answer": "Could you clarify what you mean? I want to make sure I give you the right information.",
                "route": "clarify",
            }
```

---

## Routing Within RAG: Sub-routing by Collection

When multiple document collections exist, routing can also determine which collection to search:

```python
class CollectionRoute(BaseModel):
    collection: str   # e.g. "billing", "technical", "enterprise", "general"
    reason: str

COLLECTION_ROUTER_PROMPT = """
Determine which knowledge base collection best matches this query.
Collections: billing, technical_support, enterprise, general_policies.
Return JSON: collection (string), reason (string).
"""

def route_to_collection(question: str) -> str:
    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[
            {"role": "system", "content": COLLECTION_ROUTER_PROMPT},
            {"role": "user",   "content": question},
        ],
        response_format=CollectionRoute,
    )
    return response.choices[0].message.parsed.collection
```

---

## Fallback Chains

A router should never be a hard single-point-of-failure. Define fallback behavior for every route:

```
RAG route
  ├── Retrieved chunks above threshold → LLM answer
  ├── Retrieved chunks below threshold → abstention
  └── Vector store unavailable → fallback to direct LLM (with caveat message)

Tool route
  ├── Tool succeeds → return result
  ├── Tool fails / rate limited → retry, then return error message
  └── Tool not permitted → reject with deny-by-default message

Direct route
  └── Always available (no external dependency)
```

```python
async def handle_rag(question: str, context: dict) -> dict:
    try:
        chunks = await retrieve(question)
        if not chunks:
            return {"answer": ABSTENTION_MESSAGE, "route": "rag", "abstained": True}
        return {"answer": await generate(chunks, question), "route": "rag", "abstained": False}
    except VectorStoreUnavailable:
        # Graceful degradation
        return await handle_direct(question, caveat="(Note: knowledge base temporarily unavailable)")
```

---

## Routing and Observability

Log every routing decision so you can audit and improve the router over time:

```python
import logging
logger = logging.getLogger(__name__)

def route_and_log(question: str, correlation_id: str) -> RoutingDecision:
    decision = route_query(question)

    logger.info("routing_decision", extra={
        "correlation_id": correlation_id,
        "route": decision.route,
        "confidence": decision.confidence,
        "reason": decision.reason,
    })

    return decision
```

Track the **distribution of routes** in your metrics dashboard. Unexpected spikes in `clarify` or `tool` routes may indicate prompt injection attempts or a drift in user query patterns.

---

## Further Reading

- [LangChain — Routing](https://python.langchain.com/docs/how_to/routing/)
- [LlamaIndex — Router query engine](https://docs.llamaindex.ai/en/stable/examples/query_engine/RouterQueryEngine/)
- [AI Agents Roadmap — Planning and routing patterns](https://roadmap.sh/ai-agents)
