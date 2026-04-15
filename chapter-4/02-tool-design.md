# Tool Design: Contracts, Interface Stability, and Simple Versioning

A tool is a contract between an LLM and your application. Designing that contract well determines whether the LLM calls it correctly, whether your application can evolve without breaking things, and whether you can reason about what happened when something goes wrong.

---

## The Tool as a Contract

A tool has three parts that together form its contract:

```
┌─────────────────────────────────────────────────┐
│  CONTRACT                                       │
│                                                 │
│  Name + Description  ← what the LLM reads      │
│  Input schema        ← what the LLM must send  │
│  Output schema       ← what your code returns  │
└─────────────────────────────────────────────────┘
```

Breaking any of these without a migration plan causes failures — either the LLM calls the tool incorrectly, or downstream code that consumes the output breaks.

---

## Input Contract: Precise Schemas

The input schema is a JSON Schema. Design it to be:

### Specific enough that the LLM cannot misuse it

```python
# Bad: too loose — LLM can pass anything
{
    "name": "search_orders",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"}
        }
    }
}

# Good: constrained and documented
{
    "name": "search_orders",
    "description": "Search customer orders by status or date range. Use for order lookup requests.",
    "parameters": {
        "type": "object",
        "properties": {
            "customer_id": {
                "type": "string",
                "description": "The customer's unique ID, e.g. 'cust_8821'."
            },
            "status": {
                "type": "string",
                "enum": ["pending", "shipped", "delivered", "cancelled"],
                "description": "Filter by order status. Omit to return all statuses."
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of orders to return. Default 10, max 50.",
                "minimum": 1,
                "maximum": 50,
                "default": 10
            }
        },
        "required": ["customer_id"],
        "additionalProperties": False
    }
}
```

### Use Pydantic to define and export schemas

```python
from pydantic import BaseModel, Field
from enum import Enum

class OrderStatus(str, Enum):
    pending   = "pending"
    shipped   = "shipped"
    delivered = "delivered"
    cancelled = "cancelled"

class SearchOrdersInput(BaseModel):
    customer_id: str = Field(description="The customer's unique ID, e.g. 'cust_8821'.")
    status: OrderStatus | None = Field(None, description="Filter by order status.")
    limit: int = Field(10, ge=1, le=50, description="Max orders to return (1–50).")

# Export as OpenAI tool schema
def to_openai_tool(name: str, description: str, input_model: type[BaseModel]) -> dict:
    schema = input_model.model_json_schema()
    # Remove Pydantic's $defs if present; OpenAI doesn't support $ref
    schema.pop("$defs", None)
    schema.pop("title", None)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {**schema, "additionalProperties": False},
        },
    }

search_orders_tool = to_openai_tool(
    name="search_orders",
    description="Search customer orders by status. Use when the user asks about their order history.",
    input_model=SearchOrdersInput,
)
```

---

## Output Contract: Typed Return Values

The LLM receives tool results as a string (serialized JSON). Design outputs to be:
- **Self-describing**: include field names that give context, not just values.
- **Consistent**: the same tool always returns the same structure, even on partial results.
- **Error-explicit**: errors are data, not exceptions — return them in the same schema.

```python
from pydantic import BaseModel
from typing import Literal

class Order(BaseModel):
    order_id: str
    status: str
    total_usd: float
    created_at: str

class SearchOrdersOutput(BaseModel):
    orders: list[Order]
    total_found: int
    truncated: bool = False   # True if results were capped at limit

class ToolError(BaseModel):
    error: str
    error_code: str   # e.g. "NOT_FOUND", "PERMISSION_DENIED", "RATE_LIMITED"
    retryable: bool

# Execution
def search_orders(customer_id: str, status: str | None = None, limit: int = 10) -> dict:
    try:
        orders = db.query_orders(customer_id=customer_id, status=status, limit=limit + 1)
        truncated = len(orders) > limit
        return SearchOrdersOutput(
            orders=[Order(**o) for o in orders[:limit]],
            total_found=len(orders[:limit]),
            truncated=truncated,
        ).model_dump()
    except PermissionError:
        return ToolError(
            error=f"Access denied to orders for customer {customer_id}",
            error_code="PERMISSION_DENIED",
            retryable=False,
        ).model_dump()
```

---

## Interface Stability

Tools are consumed by an LLM — which has seen your schema and generated code (its internal plan) based on it. Changing the schema mid-conversation will cause the LLM to pass arguments in the old format.

### Rules for stable interfaces

| Rule | Rationale |
|------|-----------|
| Never rename a required parameter | LLM will pass the old name; call fails |
| Never remove a required parameter | LLM won't know it's needed |
| Never change a parameter's type | LLM may pass wrong type |
| Never change the tool's `name` | LLM won't find it in the registry |
| Adding optional parameters is safe | LLM can ignore them |
| Changing `description` is safe (and encouraged) | LLM re-reads it each call |

### When you must make breaking changes: versioning

---

## Simple Versioning

When a breaking change is necessary, version the tool rather than mutating the existing one in place.

### Naming convention

```
search_orders       ← current stable version (no suffix)
search_orders_v2    ← new version with breaking changes
```

Never deprecate by removing — keep old versions in the registry until all consumers migrate. Mark deprecated tools in their description:

```python
{
    "name": "search_orders",
    "description": (
        "[DEPRECATED: use search_orders_v2 instead] "
        "Search customer orders by status."
    ),
    ...
}
```

### Registry with versions

```python
from dataclasses import dataclass
from typing import Callable

@dataclass
class ToolDefinition:
    name: str
    description: str
    input_schema: type[BaseModel]
    handler: Callable
    version: str = "1.0"
    deprecated: bool = False

TOOL_REGISTRY: dict[str, ToolDefinition] = {
    "get_inventory": ToolDefinition(
        name="get_inventory",
        description="Retrieve current stock for a product SKU.",
        input_schema=GetInventoryInput,
        handler=get_inventory,
        version="1.0",
    ),
    "search_orders": ToolDefinition(
        name="search_orders",
        description="[DEPRECATED: use search_orders_v2] Search customer orders.",
        input_schema=SearchOrdersInput,
        handler=search_orders,
        version="1.0",
        deprecated=True,
    ),
    "search_orders_v2": ToolDefinition(
        name="search_orders_v2",
        description="Search customer orders by status, date range, or amount.",
        input_schema=SearchOrdersV2Input,
        handler=search_orders_v2,
        version="2.0",
    ),
}

def get_active_tools() -> list[dict]:
    """Return OpenAI-format schemas for all non-deprecated tools."""
    return [
        to_openai_tool(td.name, td.description, td.input_schema)
        for td in TOOL_REGISTRY.values()
        if not td.deprecated
    ]
```

---

## Tool Description Best Practices

The description is the primary signal the LLM uses for tool selection. Invest time here.

| Good description pattern | Example |
|--------------------------|---------|
| State when to use it | "Use when the user asks about current stock levels or product availability." |
| State when NOT to use it | "Do NOT use for historical sales data — use get_sales_report instead." |
| Be specific about the data source | "Queries the live inventory database. Data is real-time." |
| Mention side effects explicitly | "READ-ONLY. Does not modify any data." |
| For write tools, state what changes | "Creates a new support ticket. This action cannot be undone." |

```python
GOOD_DESCRIPTION = (
    "Retrieve the current stock level for a product by SKU. "
    "Use when the user asks about inventory, availability, or stock counts. "
    "Do NOT use for order history or pricing — use search_orders or get_pricing instead. "
    "READ-ONLY: does not modify any data."
)
```

---

## Complete Tool Definition Example

```python
from pydantic import BaseModel, Field
from enum import Enum

class Warehouse(str, Enum):
    us_east = "US-EAST"
    us_west = "US-WEST"
    eu      = "EU"

class GetInventoryInput(BaseModel):
    sku: str = Field(description="Product SKU, e.g. 'SKU-1042'.")
    warehouse: Warehouse | None = Field(None, description="Filter by warehouse location.")

class InventoryItem(BaseModel):
    sku: str
    quantity: int
    warehouse: str
    last_updated: str

class GetInventoryOutput(BaseModel):
    items: list[InventoryItem]
    total_quantity: int

def get_inventory(sku: str, warehouse: str | None = None) -> dict:
    # Implementation omitted
    items = db.query_inventory(sku=sku, warehouse=warehouse)
    return GetInventoryOutput(
        items=[InventoryItem(**i) for i in items],
        total_quantity=sum(i["quantity"] for i in items),
    ).model_dump()

get_inventory_tool = to_openai_tool(
    name="get_inventory",
    description=(
        "Retrieve current stock levels for a product by SKU. "
        "Use when the user asks about availability, stock, or inventory. "
        "READ-ONLY — does not modify data."
    ),
    input_model=GetInventoryInput,
)
```

---

## Further Reading

- [OpenAI — Function calling best practices](https://platform.openai.com/docs/guides/function-calling/best-practices)
- [Pydantic — JSON Schema generation](https://docs.pydantic.dev/latest/concepts/json_schema/)
- [AI Agents Roadmap — Tool design](https://roadmap.sh/ai-agents)
