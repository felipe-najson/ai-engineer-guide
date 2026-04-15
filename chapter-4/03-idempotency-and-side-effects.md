# Idempotency and Side Effects: Read-Only vs Write, Protection Mechanisms

An LLM agent can — and in retry scenarios, will — call the same tool multiple times. Understanding which tools are safe to call repeatedly and which ones can cause irreversible harm is one of the most important safety properties of an agentic system.

---

## Definitions

### Side effects

A **side effect** is any observable change to state outside of the tool's return value: a database write, an email sent, a file created, money moved, a record deleted.

```
No side effects (safe):
  get_inventory("SKU-1042")      → reads DB, returns data, changes nothing
  calculate_discount(100, 15)    → pure computation, no external state

Side effects (dangerous to repeat):
  create_order(...)              → inserts a row in orders table
  send_email(...)                → delivers an email
  charge_payment(...)            → moves money
  delete_record(...)             → destroys data
```

### Idempotency

An operation is **idempotent** if calling it multiple times with the same arguments produces the same outcome as calling it once.

```
Idempotent:
  set_user_preference(user_id, "dark_mode", True)
  → Calling it 3 times still results in dark_mode=True. No harm done.

Non-idempotent:
  create_support_ticket(user_id, "Issue X")
  → Calling it 3 times creates 3 duplicate tickets.
```

---

## Classifying Your Tools

Label every tool in your registry with its safety class:

```python
from enum import Enum

class ToolSafety(str, Enum):
    read_only    = "read_only"     # No side effects; safe to retry freely
    idempotent   = "idempotent"    # Has side effects but safe to repeat
    write_once   = "write_once"    # Has side effects; must NOT repeat without confirmation
    destructive  = "destructive"   # Deletes or irreversibly modifies data
```

```python
TOOL_SAFETY_MAP = {
    "get_inventory":      ToolSafety.read_only,
    "search_orders":      ToolSafety.read_only,
    "calculate_discount": ToolSafety.read_only,
    "set_preference":     ToolSafety.idempotent,
    "create_order":       ToolSafety.write_once,
    "send_email":         ToolSafety.write_once,
    "charge_payment":     ToolSafety.write_once,
    "delete_account":     ToolSafety.destructive,
}
```

---

## Protection Mechanism 1: Pre-Execution Confirmation Gate

Write tools and destructive tools should require explicit confirmation before execution.

```python
def execute_tool(tool_name: str, args: dict, context: dict) -> dict:
    safety = TOOL_SAFETY_MAP.get(tool_name, ToolSafety.write_once)

    if safety in (ToolSafety.write_once, ToolSafety.destructive):
        if not context.get("user_confirmed"):
            # Halt and surface to the caller for confirmation
            raise PendingConfirmationError(
                tool_name=tool_name,
                args=args,
                message=f"Action '{tool_name}' requires confirmation before executing.",
            )

    return TOOL_REGISTRY[tool_name].handler(**args)
```

In practice, the agent loop pauses when `PendingConfirmationError` is raised, surfaces the action details to the user ("Are you sure you want to create this order for $129?"), and only calls the tool again once confirmed.

---

## Protection Mechanism 2: Idempotency Keys

For `write_once` tools that must be retried (e.g. a payment that timed out), use an **idempotency key** — a unique identifier tied to a specific logical operation. The backend deduplicates based on this key.

```python
import uuid
from functools import wraps

def with_idempotency_key(fn):
    """Decorator: adds idempotency_key to the tool args and passes it to the handler."""
    @wraps(fn)
    def wrapper(*args, idempotency_key: str | None = None, **kwargs):
        key = idempotency_key or str(uuid.uuid4())
        return fn(*args, idempotency_key=key, **kwargs)
    return wrapper

@with_idempotency_key
def charge_payment(amount_usd: float, customer_id: str, idempotency_key: str) -> dict:
    # The payment processor deduplicates using this key.
    # A second call with the same key returns the original result — no double charge.
    return payment_provider.charge(
        amount=amount_usd,
        customer=customer_id,
        idempotency_key=idempotency_key,
    )
```

### Generating stable idempotency keys

Keys must be stable across retries of the same logical action — not new UUIDs each time:

```python
import hashlib, json

def make_idempotency_key(tool_name: str, args: dict, session_id: str) -> str:
    """A key that is stable across retries for the same (session, tool, args) triple."""
    payload = json.dumps({"tool": tool_name, "args": args, "session": session_id}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:32]
```

---

## Protection Mechanism 3: Execution Deduplication in the Loop

Track which write tools have already been called in the current session to avoid accidental repeats:

```python
class AgentSession:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.executed_writes: set[str] = set()  # key = hash(tool_name + args)

    def record_write(self, tool_name: str, args: dict):
        key = make_idempotency_key(tool_name, args, self.session_id)
        self.executed_writes.add(key)

    def was_executed(self, tool_name: str, args: dict) -> bool:
        key = make_idempotency_key(tool_name, args, self.session_id)
        return key in self.executed_writes

def safe_execute_tool(session: AgentSession, tool_name: str, args: dict) -> dict:
    safety = TOOL_SAFETY_MAP.get(tool_name, ToolSafety.write_once)

    if safety == ToolSafety.write_once and session.was_executed(tool_name, args):
        return {"info": f"Tool '{tool_name}' was already executed with these arguments in this session."}

    result = TOOL_REGISTRY[tool_name].handler(**args)

    if safety in (ToolSafety.write_once, ToolSafety.idempotent, ToolSafety.destructive):
        session.record_write(tool_name, args)

    return result
```

---

## Protection Mechanism 4: Dry-Run Mode

For development and testing, run the agent in a dry-run mode where write tools log their intended action instead of executing:

```python
DRY_RUN = True  # Set via environment variable in production

def execute_tool_with_dryrun(tool_name: str, args: dict) -> dict:
    safety = TOOL_SAFETY_MAP.get(tool_name)

    if DRY_RUN and safety in (ToolSafety.write_once, ToolSafety.destructive):
        return {
            "dry_run": True,
            "would_have_called": tool_name,
            "with_args": args,
        }

    return TOOL_REGISTRY[tool_name].handler(**args)
```

---

## Summary: Protection Mechanism Decision Table

| Tool safety class | Retry safe? | Requires confirmation? | Use idempotency key? |
|-------------------|------------|----------------------|---------------------|
| `read_only` | ✓ Yes | ✗ No | ✗ No |
| `idempotent` | ✓ Yes | ✗ No | Optional |
| `write_once` | ✗ No | ✓ Yes | ✓ Yes |
| `destructive` | ✗ No | ✓ Yes (explicit) | ✓ Yes |

---

## Communicating Side Effects to the LLM

Make side effects visible in the tool description so the LLM reasons about them correctly:

```python
# Bad: LLM doesn't know this has consequences
"description": "Send a message to the customer."

# Good: LLM knows this is irreversible
"description": (
    "Send an email to the customer at their registered email address. "
    "IMPORTANT: This action is irreversible. The email is sent immediately upon calling this tool. "
    "Only call this after confirming the message content and recipient with the user."
)
```

---

## Further Reading

- [Stripe — Idempotency keys](https://stripe.com/docs/api/idempotent_requests)
- [Martin Fowler — Idempotency patterns](https://martinfowler.com/articles/patterns-of-distributed-systems/idempotent-receiver.html)
- [OpenAI — Tool safety considerations](https://platform.openai.com/docs/guides/function-calling)
