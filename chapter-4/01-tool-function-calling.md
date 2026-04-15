# Tool / Function Calling: Definition via Schemas and Robust Parsing

Tool calling (also called function calling) is the mechanism that lets an LLM request the execution of code — a database query, an API call, a calculation — and receive the result back. It is what transforms an LLM from a text generator into an agent that can take actions.

---

## How Tool Calling Works

The LLM never directly executes code. It emits a structured request — "call this function with these arguments" — and your application runs the actual code and feeds the result back.

```
User: "What's the current stock level for product SKU-1042?"
       │
       ▼
[LLM sees: user message + tool schemas]
       │
       ▼
LLM response: { "tool_call": { "name": "get_inventory", "arguments": { "sku": "SKU-1042" } } }
       │
       ▼
[Your code executes get_inventory("SKU-1042")]
       │
       ▼
Tool result: { "sku": "SKU-1042", "quantity": 34, "warehouse": "US-EAST" }
       │
       ▼
[Tool result injected back into conversation]
       │
       ▼
LLM final response: "SKU-1042 currently has 34 units in the US-EAST warehouse."
```

---

## Defining Tools via Schemas

Every tool exposed to the LLM must have a **schema** — a JSON Schema description of the function name, purpose, and parameters. The schema is what the LLM uses to decide when and how to call a tool.

### OpenAI tool schema format

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_inventory",
            "description": (
                "Retrieve the current stock level for a product by SKU. "
                "Use this when the user asks about inventory, stock, or availability."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {
                        "type": "string",
                        "description": "The product SKU identifier, e.g. 'SKU-1042'.",
                    },
                    "warehouse": {
                        "type": "string",
                        "description": "Optional warehouse filter. One of: 'US-EAST', 'US-WEST', 'EU'.",
                        "enum": ["US-EAST", "US-WEST", "EU"],
                    },
                },
                "required": ["sku"],
                "additionalProperties": False,
            },
        },
    },
]
```

### Schema quality rules

| Rule | Why it matters |
|------|---------------|
| Write a clear `description` | The LLM uses it to decide when to call the tool |
| List every parameter with its own `description` | The LLM uses parameter descriptions to fill arguments correctly |
| Use `enum` for constrained values | Prevents the LLM from inventing invalid values |
| Mark truly required fields in `required` | Prevents missing arguments at parse time |
| Set `additionalProperties: false` | Prevents the LLM from passing undeclared fields |

---

## Making a Tool Call (Python)

```python
from openai import OpenAI
import json

client = OpenAI()

def get_inventory(sku: str, warehouse: str | None = None) -> dict:
    # Real implementation would query a database
    return {"sku": sku, "quantity": 34, "warehouse": warehouse or "US-EAST"}

def calculate_discount(price: float, discount_pct: float) -> dict:
    discounted = round(price * (1 - discount_pct / 100), 2)
    return {"original_price": price, "discount_pct": discount_pct, "final_price": discounted}

TOOL_REGISTRY = {
    "get_inventory": get_inventory,
    "calculate_discount": calculate_discount,
}

def run_tool_call(tool_call) -> str:
    name = tool_call.function.name
    try:
        args = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid arguments JSON: {e}"})

    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool: {name}"})

    try:
        result = fn(**args)
        return json.dumps(result)
    except TypeError as e:
        return json.dumps({"error": f"Invalid arguments for {name}: {e}"})
    except Exception as e:
        return json.dumps({"error": f"Tool execution failed: {e}"})
```

---

## The Tool Calling Loop

A single LLM turn can request multiple tool calls. Your loop must handle this correctly:

```python
def agent_loop(messages: list[dict], tools: list[dict], max_steps: int = 5) -> str:
    for step in range(max_steps):
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=tools,
            tool_choice="auto",   # "auto" | "required" | "none" | specific tool
        )

        choice = response.choices[0]

        # No tool call — final answer
        if choice.finish_reason == "stop":
            return choice.message.content

        # Tool calls requested
        if choice.finish_reason == "tool_calls":
            # 1. Append the assistant's tool call message
            messages.append(choice.message)

            # 2. Execute each requested tool call
            for tool_call in choice.message.tool_calls:
                result = run_tool_call(tool_call)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

            # 3. Continue the loop — LLM will process results
            continue

        # Unexpected finish reason
        break

    return "Max steps reached without a final answer."
```

---

## Robust Argument Parsing

The LLM's tool call arguments are a JSON string. Parsing failures must be caught and handled before dispatching.

```python
from pydantic import BaseModel, ValidationError

class GetInventoryArgs(BaseModel):
    sku: str
    warehouse: str | None = None

class CalculateDiscountArgs(BaseModel):
    price: float
    discount_pct: float

ARG_SCHEMAS = {
    "get_inventory": GetInventoryArgs,
    "calculate_discount": CalculateDiscountArgs,
}

def parse_and_validate_args(tool_call) -> tuple[str, dict | None, str | None]:
    """Returns (tool_name, parsed_args, error_message)."""
    name = tool_call.function.name

    try:
        raw_args = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError as e:
        return name, None, f"Malformed JSON in arguments: {e}"

    schema = ARG_SCHEMAS.get(name)
    if schema is None:
        return name, None, f"No schema registered for tool: {name}"

    try:
        validated = schema(**raw_args)
        return name, validated.model_dump(), None
    except ValidationError as e:
        return name, None, f"Argument validation failed: {e}"
```

---

## Parallel Tool Calls

OpenAI supports requesting multiple tools in a single turn. Your loop must handle all of them before sending results back:

```python
# The LLM can return multiple tool_calls in one response
# All must be executed and results returned before the next LLM call

for tool_call in choice.message.tool_calls:
    name, args, error = parse_and_validate_args(tool_call)

    if error:
        result = json.dumps({"error": error})
    else:
        result = json.dumps(TOOL_REGISTRY[name](**args))

    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,  # must match the call ID exactly
        "content": result,
    })
```

---

## `tool_choice` Parameter

Controls whether and which tool the LLM must call:

| Value | Behavior |
|-------|---------|
| `"auto"` | LLM decides whether to call a tool or respond directly |
| `"required"` | LLM must call at least one tool |
| `"none"` | LLM cannot call tools in this turn |
| `{"type": "function", "function": {"name": "X"}}` | LLM must call tool X specifically |

Use `"required"` when you know the LLM needs to look something up before answering. Use `"none"` for the final synthesis step after all tool results are in.

---

## Common Tool Calling Mistakes

| Mistake | Consequence | Fix |
|---------|------------|-----|
| Vague `description` | LLM calls wrong tool or wrong arguments | Be specific: "Use when user asks about X, not Y" |
| Missing parameter descriptions | LLM guesses wrong argument values | Document every parameter |
| Not handling `tool_calls` finish reason | Loop breaks silently | Always check `finish_reason` |
| Forgetting to append assistant message before tool results | API error | Always `messages.append(choice.message)` first |
| No max_steps limit | Infinite loop possible | Always set and enforce `max_steps` |
| Crashing on tool execution error | Unhandled exception breaks the loop | Catch all exceptions; return error JSON |

---

## Further Reading

- [OpenAI — Function calling guide](https://platform.openai.com/docs/guides/function-calling)
- [Anthropic — Tool use](https://docs.anthropic.com/en/docs/build-with-claude/tool-use)
- [AI Agents Roadmap — Acting / Tool Invocation](https://roadmap.sh/ai-agents)
