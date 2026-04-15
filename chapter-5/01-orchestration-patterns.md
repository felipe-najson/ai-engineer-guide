# Orchestration Patterns: Router→Specialists, Planner/Executor, ReAct

Orchestration patterns are reusable architectures for coordinating LLMs, tools, and state across multiple steps. Choosing the right pattern for a task determines how predictable, debuggable, and reliable the system will be. This document covers the three most important patterns and when to use each.

---

## Why Patterns Matter

An autonomous agent that "figures it out" is tempting but fragile in production. Explicit orchestration patterns:

- Make control flow **visible and testable** — you can trace every decision.
- Enable **per-step validation** — each transition can be verified before proceeding.
- Make failures **localized** — a problem in the "writing" step doesn't corrupt the "retrieval" step.
- Allow **deterministic replay** — the same input through the same graph produces the same path.

---

## Pattern 1: Router → Specialists

A central router LLM analyzes the request and dispatches it to one of several specialized sub-agents or handlers. Each specialist is optimized (prompted, tooled, configured) for its specific task.

```
User request
      │
      ▼
  [Router LLM]
      │
      ├──→ [Billing Specialist]    (billing questions)
      ├──→ [Technical Specialist]  (product/technical questions)
      ├──→ [RAG Agent]             (documentation lookup)
      └──→ [Direct Response]       (simple/general questions)
```

### When to use

- Multiple distinct task types that require different prompts, tools, or models.
- When combining everything into one agent would make the system prompt too long and unfocused.
- When you want to apply different cost models (use a cheap model for simple tasks, a powerful model for complex ones).

### Implementation

```python
from pydantic import BaseModel
from enum import Enum

class SpecialistRoute(str, Enum):
    billing    = "billing"
    technical  = "technical"
    rag        = "rag"
    direct     = "direct"

class RouterDecision(BaseModel):
    route: SpecialistRoute
    reason: str
    confidence: float

ROUTER_SYSTEM_PROMPT = """
You are a request router. Classify the user's request into one of:
- "billing": questions about payments, invoices, subscriptions, pricing
- "technical": product features, how-to, integrations, troubleshooting
- "rag": questions that require looking up internal documentation
- "direct": general questions, greetings, simple factual queries

Return JSON: route, reason, confidence (0-1).
"""

def route(question: str) -> RouterDecision:
    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user",   "content": question},
        ],
        response_format=RouterDecision,
    )
    return response.choices[0].message.parsed

SPECIALISTS: dict[SpecialistRoute, callable] = {
    SpecialistRoute.billing:   billing_agent,
    SpecialistRoute.technical: technical_agent,
    SpecialistRoute.rag:       rag_agent,
    SpecialistRoute.direct:    direct_response,
}

def handle(question: str, context: dict) -> str:
    decision = route(question)
    specialist = SPECIALISTS[decision.route]
    return specialist(question, context)
```

### Strengths and limits

| Strength | Limit |
|----------|-------|
| Clear separation of concerns | Router is a single point of failure |
| Easy to add/remove specialists | One-shot routing — no mid-task rerouting |
| Each specialist can be tested independently | Ambiguous requests may be misrouted |

---

## Pattern 2: Planner / Executor

A Planner LLM breaks the task into a sequence of steps. An Executor LLM (or tool runner) carries them out one by one. The Planner can optionally re-plan based on intermediate results.

```
User task
    │
    ▼
[Planner LLM]  →  produces: [step_1, step_2, step_3, ...]
    │
    ▼
[Executor: step_1]  →  result_1
    │
    ▼
[Executor: step_2]  →  result_2
    │
    ▼
[Executor: step_3]  →  result_3
    │
    ▼
[Planner review]  →  synthesize final answer
```

### When to use

- Tasks that require planning before acting (research, report generation, multi-step workflows).
- When the number of steps is not known in advance.
- When intermediate results should inform subsequent steps.

### Implementation

```python
from pydantic import BaseModel

class ExecutionStep(BaseModel):
    step_id: int
    description: str
    tool_to_use: str | None   # None = LLM reasoning step, no tool call
    expected_output: str

class Plan(BaseModel):
    goal: str
    steps: list[ExecutionStep]

PLANNER_PROMPT = """
You are a task planner. Break the user's goal into a sequential list of concrete steps.
Each step should have: step_id (int), description, tool_to_use (or null), expected_output.
Return JSON: goal (string), steps (array).
"""

def plan(goal: str, available_tools: list[str]) -> Plan:
    tools_list = "\n".join(f"- {t}" for t in available_tools)
    response = client.beta.chat.completions.parse(
        model="gpt-4o",
        temperature=0.0,
        messages=[
            {"role": "system", "content": PLANNER_PROMPT},
            {"role": "user",   "content": f"Goal: {goal}\n\nAvailable tools:\n{tools_list}"},
        ],
        response_format=Plan,
    )
    return response.choices[0].message.parsed

def execute_plan(plan: Plan, context: AgentContext) -> dict:
    results = {}
    for step in plan.steps:
        if step.tool_to_use:
            result = authorized_tool_execute(step.tool_to_use, {}, context)
        else:
            result = llm_reasoning_step(step.description, results)
        results[step.step_id] = result

    return synthesize(plan.goal, results)
```

### Strengths and limits

| Strength | Limit |
|----------|-------|
| Handles open-ended tasks | Planner can generate invalid or unexecutable steps |
| Steps are explicit and loggable | Plan quality depends heavily on the Planner LLM |
| Can re-plan on failure | Two-LLM architecture adds latency |

---

## Pattern 3: ReAct (Reason + Act) — With Limits

ReAct is the pattern most LLM frameworks default to. The model interleaves **reasoning** (a "thought" about what to do next) with **actions** (tool calls), building up to a final answer iteratively.

```
User: "What is the stock level for SKU-1042 and what is its current price?"

Step 1:
  Thought: I need to get inventory for SKU-1042.
  Action: get_inventory(sku="SKU-1042")
  Observation: {"quantity": 34}

Step 2:
  Thought: Now I need the price.
  Action: get_pricing(sku="SKU-1042")
  Observation: {"price_usd": 49.99}

Step 3:
  Thought: I have both pieces of information. I can now answer.
  Final Answer: "SKU-1042 has 34 units in stock at $49.99."
```

### Implementation (native with OpenAI tool calls)

Standard OpenAI function calling already implements ReAct implicitly — the LLM reasons internally before deciding which tool to call. You don't need a special framework to implement it.

```python
def react_agent(question: str, context: AgentContext, max_steps: int = 8) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Think step by step before calling tools."},
        {"role": "user",   "content": question},
    ]
    tools = get_tools_for_context(context)

    for step in range(max_steps):
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        choice = response.choices[0]

        if choice.finish_reason == "stop":
            return choice.message.content

        if choice.finish_reason == "tool_calls":
            messages.append(choice.message)
            for tool_call in choice.message.tool_calls:
                _, args, err = parse_and_validate_args(tool_call)
                result = (
                    authorized_tool_execute(tool_call.function.name, args, context)
                    if not err else {"error": err}
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result),
                })

    return "Could not complete the task within the allowed steps."
```

### The Critical Limit: Explicit max_steps

ReAct without a step limit can loop indefinitely. **Always enforce `max_steps`** and treat it as a hard stop, not a suggestion. See `04-stop-conditions.md` for the full stop-condition stack.

### Strengths and limits

| Strength | Limit |
|----------|-------|
| Flexible — handles unknown task shapes | Non-deterministic path — hard to test exhaustively |
| Requires no upfront planning step | Can hallucinate tool calls or loop without progress |
| Works well for open-ended research | Harder to reason about at audit time |

---

## Choosing a Pattern

| Signal | Recommended pattern |
|--------|-------------------|
| Multiple distinct task types | Router → Specialists |
| Known sequence of steps, open-ended length | Planner / Executor |
| Open-ended exploration with tools | ReAct (with strict limits) |
| High reliability required | State Machine (Chapter 5, LangGraph) |
| Mix of planning + specialized execution | Planner / Executor + Router specialists |

For **production systems where reliability matters most**, prefer the State Machine approach (explicit nodes, transitions, and per-node validation) over pure ReAct. ReAct is best for prototyping and for tasks where the exact path cannot be predetermined.

---

## Further Reading

- [ReAct paper (Yao et al., 2022)](https://arxiv.org/abs/2210.03629)
- [LangGraph — Orchestration patterns](https://langchain-ai.github.io/langgraph/concepts/)
- [AI Agents Roadmap — Agent Architectures](https://roadmap.sh/ai-agents)
