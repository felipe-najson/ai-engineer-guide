# Controls: Allowlist, Context-Based Permissions, and Deny by Default

An LLM agent with unrestricted access to your tools is a liability. The principle of **deny by default** means the agent can only do what is explicitly permitted — for this user, in this context, right now. Everything else is rejected before execution.

---

## The Deny-by-Default Principle

In traditional software, a function call either succeeds or throws an exception. In an agentic system, the LLM decides which tools to call. This requires an explicit authorization layer that runs before every tool execution:

```
LLM requests: create_order(customer_id="cust_999", total=450.00)
                    │
                    ▼
          [Authorization layer]
          ├── Is "create_order" in the tool allowlist for this context?
          ├── Does this user have permission to create orders?
          ├── Is the amount within the allowed budget?
          └── (all pass) → execute tool
```

If any check fails → reject with an informative error; do not execute.

**The default answer to "can this tool be called?" is always NO** — unless all relevant checks pass.

---

## Layer 1: Tool Allowlist

Define the exact set of tools available for each context (endpoint, user role, session type). Tools not on the list simply do not exist from the agent's perspective.

```python
from dataclasses import dataclass, field

@dataclass
class AgentContext:
    user_id: str
    user_role: str       # "customer", "support_agent", "admin"
    session_type: str    # "chat", "automation", "internal"
    allowed_tools: set[str] = field(default_factory=set)
    metadata: dict = field(default_factory=dict)

# Allowlists per role
TOOL_ALLOWLISTS: dict[str, set[str]] = {
    "customer": {
        "get_inventory",
        "search_orders",
        "calculate_discount",
        "get_faq",
    },
    "support_agent": {
        "get_inventory",
        "search_orders",
        "calculate_discount",
        "get_faq",
        "update_order_status",
        "send_email",
    },
    "admin": {
        "get_inventory",
        "search_orders",
        "calculate_discount",
        "get_faq",
        "update_order_status",
        "send_email",
        "delete_order",
        "export_customer_data",
    },
}

def build_context(user_id: str, user_role: str) -> AgentContext:
    allowed = TOOL_ALLOWLISTS.get(user_role, set())  # deny all if role unknown
    return AgentContext(
        user_id=user_id,
        user_role=user_role,
        session_type="chat",
        allowed_tools=allowed,
    )

def get_tools_for_context(context: AgentContext) -> list[dict]:
    """Return OpenAI-format tool schemas for only the allowed tools."""
    return [
        to_openai_tool(td.name, td.description, td.input_schema)
        for name, td in TOOL_REGISTRY.items()
        if name in context.allowed_tools and not td.deprecated
    ]
```

By passing only the allowed tools to the LLM, the model physically cannot request a tool it's not authorized to use.

---

## Layer 2: Context-Based Permissions (Runtime Checks)

Even within the allowlist, some tool calls require additional runtime authorization based on the specific arguments — not just the tool name.

### Example: resource ownership

A customer can call `search_orders`, but only for their own orders — not another customer's:

```python
class PermissionDenied(Exception):
    def __init__(self, tool: str, reason: str):
        self.tool = tool
        self.reason = reason
        super().__init__(f"Permission denied for '{tool}': {reason}")

def check_runtime_permission(tool_name: str, args: dict, context: AgentContext):
    match tool_name:
        case "search_orders":
            if context.user_role == "customer":
                # Customers can only search their own orders
                requested_id = args.get("customer_id")
                if requested_id != context.user_id:
                    raise PermissionDenied(
                        tool_name,
                        f"Customers may only access their own orders. "
                        f"Requested: {requested_id}, Caller: {context.user_id}",
                    )

        case "export_customer_data":
            # Always requires admin role
            if context.user_role != "admin":
                raise PermissionDenied(tool_name, "Requires admin role.")

        case "send_email":
            # Support agents can only email the customer in the current session
            recipient = args.get("recipient_email")
            allowed_recipient = context.metadata.get("customer_email")
            if recipient != allowed_recipient:
                raise PermissionDenied(
                    tool_name,
                    f"Email recipient {recipient} is not the customer in this session.",
                )
```

### Example: amount / scope limits

```python
        case "charge_payment":
            max_charge = {"customer": 0, "support_agent": 500, "admin": 10_000}
            limit = max_charge.get(context.user_role, 0)
            amount = args.get("amount_usd", 0)
            if amount > limit:
                raise PermissionDenied(
                    tool_name,
                    f"Charge of ${amount} exceeds limit of ${limit} for role '{context.user_role}'.",
                )
```

---

## Layer 3: HTTP Domain Allowlist

When tools make outbound HTTP requests (web search, webhook calls, external APIs), restrict which domains they can contact:

```python
from urllib.parse import urlparse

ALLOWED_HTTP_DOMAINS = {
    "api.openai.com",
    "api.stripe.com",
    "api.sendgrid.com",
    "internal-api.acme.com",
}

def safe_http_get(url: str) -> dict:
    domain = urlparse(url).netloc
    if domain not in ALLOWED_HTTP_DOMAINS:
        raise PermissionDenied(
            "http_request",
            f"Domain '{domain}' is not in the allowed list.",
        )
    # Proceed with the request
    import httpx
    return httpx.get(url, timeout=10).json()
```

---

## Composing All Layers: The Authorization Gate

```python
import json

def authorized_tool_execute(
    tool_name: str,
    args: dict,
    context: AgentContext,
) -> dict:

    # Layer 1: Allowlist check
    if tool_name not in context.allowed_tools:
        return {
            "error": f"Tool '{tool_name}' is not available in this context.",
            "error_code": "TOOL_NOT_ALLOWED",
        }

    # Layer 2: Runtime permission check
    try:
        check_runtime_permission(tool_name, args, context)
    except PermissionDenied as e:
        return {
            "error": e.reason,
            "error_code": "PERMISSION_DENIED",
        }

    # Layer 3: Side-effect / idempotency checks (see doc 03)
    safety = TOOL_SAFETY_MAP.get(tool_name, ToolSafety.write_once)
    if safety in (ToolSafety.write_once, ToolSafety.destructive):
        if not context.metadata.get("user_confirmed"):
            return {
                "error": f"Action '{tool_name}' requires user confirmation before executing.",
                "error_code": "CONFIRMATION_REQUIRED",
                "action_details": args,
            }

    # All checks passed — execute
    try:
        result = TOOL_REGISTRY[tool_name].handler(**args)
        return result
    except Exception as e:
        return {"error": str(e), "error_code": "EXECUTION_ERROR"}
```

---

## Tool Call in the Agent Loop with Authorization

```python
for tool_call in choice.message.tool_calls:
    name, parsed_args, parse_error = parse_and_validate_args(tool_call)

    if parse_error:
        result = json.dumps({"error": parse_error, "error_code": "INVALID_ARGS"})
    else:
        result_dict = authorized_tool_execute(name, parsed_args, context)
        result = json.dumps(result_dict)

    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": result,
    })
```

The LLM receives the error JSON as the tool result. It can then either explain the restriction to the user or try an alternative approach.

---

## Deny-by-Default Checklist

- [ ] Tools not on the allowlist are never exposed to the LLM for the current context.
- [ ] Every write tool performs a runtime ownership/scope check before executing.
- [ ] HTTP-calling tools restrict outbound domains to an explicit allowlist.
- [ ] Write-once and destructive tools require user confirmation before execution.
- [ ] Authorization errors return structured JSON (not exceptions) so the LLM can relay them.
- [ ] Allowlists are defined per role/context in a config — not hardcoded per tool.

---

## Further Reading

- [OWASP — Principle of Least Privilege](https://owasp.org/www-community/vulnerabilities/Least_Privilege_Violation)
- [OpenAI — Safety best practices for tool use](https://platform.openai.com/docs/guides/safety-best-practices)
- [AI Agents Roadmap — Security and permissions](https://roadmap.sh/ai-agents)
