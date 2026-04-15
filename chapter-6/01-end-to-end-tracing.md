# End-to-End Tracing: Request → Retrieval → Prompt → Tool Calls → Output

Tracing is the ability to follow a single user request through every step of your AI pipeline and reconstruct exactly what happened — which chunks were retrieved, what prompt was sent, which tools were called, and what the model said. Without it, debugging production failures is guesswork.

---

## Why Tracing is Different from Logging

Regular application logging captures events. **Tracing** captures the causal chain — every event is linked to the original request that triggered it, in order, with timing.

```
Logging:  [INFO] LLM called  [INFO] Tool executed  [ERROR] Validation failed
          ↑ Three unrelated events — impossible to correlate

Tracing:  request_id=abc123
            → span: llm_call (50ms)
            → span: tool_call:get_inventory (120ms)
            → span: llm_call (80ms)
            → span: validation_failed (cause: missing field)
          ↑ One causal tree — immediately debuggable
```

---

## The Correlation ID Pattern

A **correlation ID** is a unique identifier generated at request entry that is passed through every downstream operation. Every log, metric, and trace span emitted during that request includes this ID.

```python
import uuid

def generate_correlation_id() -> str:
    return str(uuid.uuid4())

# FastAPI middleware — inject into every request
from fastapi import FastAPI, Request
from starlette.middleware.base import BaseHTTPMiddleware

app = FastAPI()

class CorrelationIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # Honour incoming header (useful for distributed tracing)
        cid = request.headers.get("X-Correlation-ID") or generate_correlation_id()
        request.state.correlation_id = cid

        response = await call_next(request)
        response.headers["X-Correlation-ID"] = cid
        return response

app.add_middleware(CorrelationIdMiddleware)
```

---

## The Full Trace Anatomy

For a RAG + tool-calling pipeline, a complete trace covers five spans:

```
correlation_id: abc123
│
├── [1] request_received       latency: 0ms
│         user_id, endpoint, input_length
│
├── [2] input_guardrails       latency: 180ms
│         pii_detected, topic_check, injection_check
│
├── [3] retrieval              latency: 95ms
│         query_embedding_ms, n_chunks_returned, top_similarity_score
│
├── [4] llm_call (turn 1)      latency: 620ms
│         model, input_tokens, output_tokens, finish_reason
│
├── [5] tool_call:get_inventory latency: 140ms
│         tool_name, args, result_summary, error
│
├── [6] llm_call (turn 2)      latency: 510ms
│         model, input_tokens, output_tokens, finish_reason="stop"
│
├── [7] output_guardrails       latency: 290ms
│         groundedness_score, relevance_score, passed
│
└── [8] response_sent           total_latency: 1835ms, total_cost: $0.0042
```

---

## Implementation: Tracing with Langfuse

[Langfuse](https://langfuse.com/) is a purpose-built LLM observability platform that can run self-hosted via Docker. It captures traces, spans, token counts, costs, and evaluation scores.

### Setup

```bash
pip install langfuse
```

```python
from langfuse import Langfuse
import os

langfuse = Langfuse(
    public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
    secret_key=os.environ["LANGFUSE_SECRET_KEY"],
    host=os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com"),
)
```

### Tracing a full RAG + tool pipeline

```python
def handle_request(question: str, user_id: str, correlation_id: str) -> dict:
    # Create root trace
    trace = langfuse.trace(
        name="rag_pipeline",
        user_id=user_id,
        session_id=correlation_id,
        input={"question": question},
        metadata={"correlation_id": correlation_id},
    )

    try:
        # Span 1: Input guardrails
        with trace.span(name="input_guardrails") as span:
            guardrail_result = run_input_guardrails(question)
            span.update(output={"passed": guardrail_result.passed, "triggered": guardrail_result.triggered_rules})
            if not guardrail_result.passed:
                trace.update(output={"answer": guardrail_result.rejection_message})
                return {"answer": guardrail_result.rejection_message}

        # Span 2: Retrieval
        with trace.span(name="retrieval") as span:
            query_embedding = embed(guardrail_result.cleaned_query)
            chunks = retrieve_with_threshold(session, query_embedding)
            span.update(output={
                "n_chunks": len(chunks),
                "top_score": chunks[0].similarity if chunks else 0,
            })

        # Span 3: LLM generation (use Langfuse generation span for cost tracking)
        generation = trace.generation(
            name="llm_generation",
            model="gpt-4o",
            input=build_messages(chunks, question),
        )
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=build_messages(chunks, question),
        )
        generation.end(
            output=response.choices[0].message.content,
            usage={
                "input": response.usage.prompt_tokens,
                "output": response.usage.completion_tokens,
            },
        )

        answer = response.choices[0].message.content
        trace.update(output={"answer": answer})
        return {"answer": answer, "sources": [c.doc_id for c in chunks]}

    except Exception as e:
        trace.update(output={"error": str(e)}, level="ERROR")
        raise
```

---

## Implementation: Tracing with OpenTelemetry (OTel)

OpenTelemetry is the vendor-neutral standard for distributed tracing. Use it when you need traces to integrate with your existing infrastructure (Datadog, Jaeger, Grafana Tempo, etc.).

```bash
pip install opentelemetry-sdk opentelemetry-exporter-otlp
```

```python
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

# Configure provider and exporter
provider = TracerProvider()
provider.add_span_processor(
    BatchSpanProcessor(OTLPSpanExporter(endpoint="http://localhost:4317"))
)
otel_trace.set_tracer_provider(provider)
tracer = otel_trace.get_tracer("ai-pipeline")

def handle_request_otel(question: str, correlation_id: str) -> dict:
    with tracer.start_as_current_span("rag_pipeline") as root_span:
        root_span.set_attribute("correlation_id", correlation_id)
        root_span.set_attribute("question_length", len(question))

        with tracer.start_as_current_span("retrieval") as span:
            chunks = retrieve(question)
            span.set_attribute("n_chunks", len(chunks))

        with tracer.start_as_current_span("llm_call") as span:
            response = call_llm(chunks, question)
            span.set_attribute("input_tokens", response.usage.prompt_tokens)
            span.set_attribute("output_tokens", response.usage.completion_tokens)
            span.set_attribute("finish_reason", response.choices[0].finish_reason)

        return {"answer": response.choices[0].message.content}
```

---

## Tracing Tool Calls

Each tool call within an agent loop should be a child span of the parent LLM trace:

```python
def instrumented_tool_execute(tool_name: str, args: dict, trace) -> dict:
    with trace.span(name=f"tool_call:{tool_name}") as span:
        span.update(input=redact_sensitive(args))
        t0 = time.perf_counter()

        try:
            result = TOOL_REGISTRY[tool_name].handler(**args)
            span.update(
                output=summarize_result(result),
                metadata={"duration_ms": (time.perf_counter() - t0) * 1000},
            )
            return result
        except Exception as e:
            span.update(output={"error": str(e)}, level="ERROR")
            raise
```

---

## The Required Header: X-Correlation-ID

The Chapter 6 project contract requires `X-Correlation-ID` as a mandatory request header. Enforce it at the API layer:

```python
from fastapi import FastAPI, Header, HTTPException

@app.post("/research")
async def research(
    topic: str,
    x_correlation_id: str = Header(..., alias="X-Correlation-ID"),
):
    if not x_correlation_id:
        raise HTTPException(status_code=400, detail="X-Correlation-ID header is required.")

    return await run_pipeline(topic=topic, correlation_id=x_correlation_id)
```

---

## Docker Compose: Self-hosted Langfuse

```yaml
# docker-compose.yml
services:
  langfuse-server:
    image: langfuse/langfuse:latest
    ports:
      - "3000:3000"
    environment:
      DATABASE_URL: postgresql://langfuse:langfuse@postgres:5432/langfuse
      NEXTAUTH_SECRET: "change-me-in-production"
      SALT: "change-me-in-production"
      NEXTAUTH_URL: "http://localhost:3000"

  postgres:
    image: postgres:16
    environment:
      POSTGRES_USER: langfuse
      POSTGRES_PASSWORD: langfuse
      POSTGRES_DB: langfuse
    volumes:
      - langfuse_pg:/var/lib/postgresql/data

volumes:
  langfuse_pg:
```

```bash
docker compose up -d
# Access at http://localhost:3000
```

---

## Trace Completeness Checklist

- [ ] Every request generates a unique `correlation_id` and it appears in all downstream logs.
- [ ] Retrieval spans include: query length, n_chunks, top similarity score.
- [ ] LLM spans include: model, input_tokens, output_tokens, finish_reason, latency_ms.
- [ ] Tool call spans include: tool_name, args (redacted), result_summary, duration_ms, error.
- [ ] Guardrail spans include: passed/failed, triggered rules.
- [ ] End-to-end latency is recorded on the root span.
- [ ] Errors are captured on their span with `level="ERROR"`.
- [ ] The `X-Correlation-ID` header is returned in every API response.

---

## Further Reading

- [Langfuse documentation](https://langfuse.com/docs)
- [LangSmith — Tracing](https://docs.smith.langchain.com/tracing)
- [OpenTelemetry Python SDK](https://opentelemetry-python.readthedocs.io/)
- [AI Engineer Roadmap — LLMOps](https://roadmap.sh/ai-engineer)
