# Orchestration: Controlled Loop with Max Steps, Max Tokens/Cost, and Stop Conditions

An agentic loop is a while-loop that runs until the LLM decides it is done. Without explicit limits, it can run forever — burning tokens, money, and time. Orchestration is the set of controls that make this loop safe and predictable.

---

## The Anatomy of the Agent Loop

```
Initialize state
    │
    ▼
┌───────────────────────────────────┐
│  Call LLM                         │
│    │                              │
│    ├── finish_reason="stop"       │──→ Return final answer
│    │                              │
│    └── finish_reason="tool_calls" │
│         │                         │
│         ▼                         │
│    Execute tool calls             │
│         │                         │
│         ▼                         │
│    Append results to messages     │
│         │                         │
│         ▼                         │
│    Check stop conditions ─────────│──→ Stop if any triggered
│         │                         │
└─────────┘  (loop)
```

Every iteration of this loop must check **all stop conditions before making the next LLM call** — not just after.

---

## Stop Condition 1: Max Steps

The most fundamental limit. A step = one LLM call. If the agent hasn't reached a conclusion in N steps, something is wrong — either the task is unsolvable, or the agent is stuck in a loop.

```python
MAX_STEPS = 10   # reasonable default for most tasks

for step in range(MAX_STEPS):
    response = client.chat.completions.create(...)

    if response.choices[0].finish_reason == "stop":
        return response.choices[0].message.content   # done

    # ... handle tool calls ...

# Exhausted all steps
raise MaxStepsExceeded(f"Agent did not complete in {MAX_STEPS} steps.")
```

### Setting a sensible max_steps

| Task type | Recommended max_steps |
|-----------|----------------------|
| Simple lookup (1–2 tools) | 3–5 |
| Multi-step research | 8–15 |
| Complex automated workflow | 15–25 |

Start conservative. If legitimate tasks are hitting the limit, raise it incrementally and add monitoring to understand why.

---

## Stop Condition 2: Max Tokens / Cost Budget

Tokens = cost. Set a cumulative token budget for the entire agent run — not just per call.

```python
from dataclasses import dataclass, field

@dataclass
class BudgetTracker:
    max_input_tokens: int = 50_000
    max_output_tokens: int = 10_000
    max_cost_usd: float = 0.50
    input_price_per_1m: float = 2.50   # gpt-4o
    output_price_per_1m: float = 10.00

    _total_input: int = field(default=0, init=False)
    _total_output: int = field(default=0, init=False)

    def record(self, input_tokens: int, output_tokens: int):
        self._total_input += input_tokens
        self._total_output += output_tokens

    @property
    def total_cost_usd(self) -> float:
        return (
            self._total_input / 1_000_000 * self.input_price_per_1m
            + self._total_output / 1_000_000 * self.output_price_per_1m
        )

    def check(self) -> str | None:
        """Returns a reason string if budget is exceeded, else None."""
        if self._total_input > self.max_input_tokens:
            return f"Input token budget exceeded ({self._total_input} > {self.max_input_tokens})"
        if self._total_output > self.max_output_tokens:
            return f"Output token budget exceeded ({self._total_output} > {self.max_output_tokens})"
        if self.total_cost_usd > self.max_cost_usd:
            return f"Cost budget exceeded (${self.total_cost_usd:.4f} > ${self.max_cost_usd})"
        return None
```

Integration in the loop:

```python
budget = BudgetTracker(max_cost_usd=0.50)

for step in range(MAX_STEPS):
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        tools=tools,
    )

    budget.record(
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
    )

    # Check budget after each step
    budget_violation = budget.check()
    if budget_violation:
        return AgentResult(
            answer="The request exceeded the processing budget and could not be completed.",
            stopped_reason=f"budget: {budget_violation}",
            steps_used=step + 1,
        )

    if response.choices[0].finish_reason == "stop":
        return AgentResult(answer=response.choices[0].message.content, steps_used=step + 1)

    # ... execute tool calls ...
```

---

## Stop Condition 3: Progress Detection (No-Op Loop)

If the agent calls the same tool with the same arguments twice in a row, it is stuck. Detect and break this loop:

```python
import json

def make_call_fingerprint(tool_name: str, args: dict) -> str:
    return json.dumps({"tool": tool_name, "args": args}, sort_keys=True)

recent_calls: list[str] = []
STALL_WINDOW = 3   # if the same call appears twice in the last 3, it's a loop

for step in range(MAX_STEPS):
    # ... execute and get tool calls ...

    for tool_call in choice.message.tool_calls:
        fp = make_call_fingerprint(tool_call.function.name, json.loads(tool_call.function.arguments))

        recent_calls.append(fp)
        if len(recent_calls) > STALL_WINDOW:
            recent_calls.pop(0)

        # Detect repeated call
        if recent_calls.count(fp) >= 2:
            return AgentResult(
                answer="I was unable to make progress on this task.",
                stopped_reason="stalled: repeated tool call detected",
                steps_used=step + 1,
            )
```

---

## Stop Condition 4: Quality Gate

Optionally, check the quality of the final answer before returning it. If the answer is too short, empty, or fails a format check, treat it as a failure:

```python
def is_acceptable_answer(answer: str) -> bool:
    if not answer or len(answer.strip()) < 20:
        return False
    # Additional checks: required fields, no error strings, etc.
    return True

if response.choices[0].finish_reason == "stop":
    answer = response.choices[0].message.content
    if not is_acceptable_answer(answer):
        # Try once more with a prompt nudge
        messages.append({"role": "user", "content": "Please provide a complete answer."})
        continue
    return AgentResult(answer=answer, steps_used=step + 1)
```

---

## Complete Orchestration Loop

```python
from dataclasses import dataclass

@dataclass
class AgentResult:
    answer: str
    steps_used: int
    total_cost_usd: float
    stopped_reason: str   # "completed", "max_steps", "budget", "stalled", "error"
    tool_calls_log: list[dict]

def run_agent(
    messages: list[dict],
    context: AgentContext,
    max_steps: int = 10,
    max_cost_usd: float = 0.50,
) -> AgentResult:
    budget = BudgetTracker(max_cost_usd=max_cost_usd)
    tools = get_tools_for_context(context)
    tool_log = []
    recent_fps: list[str] = []

    for step in range(max_steps):
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        budget.record(response.usage.prompt_tokens, response.usage.completion_tokens)

        # Budget check
        violation = budget.check()
        if violation:
            return AgentResult(
                answer="Request exceeded processing budget.",
                steps_used=step + 1,
                total_cost_usd=budget.total_cost_usd,
                stopped_reason=f"budget: {violation}",
                tool_calls_log=tool_log,
            )

        choice = response.choices[0]

        # Final answer
        if choice.finish_reason == "stop":
            return AgentResult(
                answer=choice.message.content,
                steps_used=step + 1,
                total_cost_usd=budget.total_cost_usd,
                stopped_reason="completed",
                tool_calls_log=tool_log,
            )

        # Tool calls
        messages.append(choice.message)

        for tool_call in choice.message.tool_calls:
            name = tool_call.function.name
            raw_args = tool_call.function.arguments

            # Stall detection
            fp = make_call_fingerprint(name, json.loads(raw_args))
            recent_fps.append(fp)
            if len(recent_fps) > 3:
                recent_fps.pop(0)
            if recent_fps.count(fp) >= 2:
                return AgentResult(
                    answer="Unable to complete the task — the agent stopped making progress.",
                    steps_used=step + 1,
                    total_cost_usd=budget.total_cost_usd,
                    stopped_reason="stalled",
                    tool_calls_log=tool_log,
                )

            # Execute with authorization
            _, parsed_args, parse_error = parse_and_validate_args(tool_call)
            if parse_error:
                result_str = json.dumps({"error": parse_error})
            else:
                result_dict = authorized_tool_execute(name, parsed_args, context)
                result_str = json.dumps(result_dict)

            tool_log.append({"step": step, "tool": name, "args": parsed_args, "result": result_str})

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result_str,
            })

    return AgentResult(
        answer="The request could not be completed within the allowed number of steps.",
        steps_used=max_steps,
        total_cost_usd=budget.total_cost_usd,
        stopped_reason="max_steps",
        tool_calls_log=tool_log,
    )
```

---

## Stop Condition Summary

| Condition | Trigger | Default threshold |
|-----------|---------|------------------|
| Max steps | Step count ≥ limit | 10 |
| Token budget | Cumulative input or output tokens ≥ limit | Task-dependent |
| Cost budget | Cumulative cost ≥ limit | $0.50 |
| Stall detection | Same tool+args called twice in last N calls | Window of 3 |
| Quality gate | Final answer fails quality check | Optional |
| Error budget | N consecutive tool errors | 3 consecutive errors |

---

## Further Reading

- [LangChain — AgentExecutor stop conditions](https://python.langchain.com/docs/how_to/agent_executor/)
- [LangGraph — Cycles and stopping](https://langchain-ai.github.io/langgraph/concepts/low_level/#cycles)
- [AI Agents Roadmap — Orchestration patterns](https://roadmap.sh/ai-agents)
