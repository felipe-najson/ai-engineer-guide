# Privacy: Logging Criteria and Handling Sensitive Data

Every time your AI pipeline processes a user request, it touches potentially sensitive data — names, emails, medical details, financial information. Production systems must be deliberate about what gets logged, where it goes, and how long it lives. This is not only an engineering concern but a legal one (GDPR, HIPAA, CCPA).

---

## The Privacy Decision Framework

For every piece of data flowing through the pipeline, ask three questions:

1. **Do we need to log this at all?** (Necessity)
2. **How long does it need to be stored?** (Retention)
3. **Who is allowed to see it?** (Access control)

Default answers: **No, 30 days, minimum required role.**

---

## What to Log vs What to Redact

### Always log (no PII, safely structured)

| Data | Example | Why |
|------|---------|-----|
| Correlation ID | `abc-123-xyz` | Debugging without exposing content |
| User ID (hashed or opaque) | `u_8821` | Analytics without identifying the user |
| Endpoint + HTTP method | `POST /ask` | Traffic analysis |
| Response latency | `1240ms` | Performance monitoring |
| Token counts | `input=320, output=145` | Cost monitoring |
| Model name | `gpt-4o` | Cost attribution |
| Abstention flag | `true/false` | Quality monitoring |
| Guardrail result | `{passed: true, triggered: []}` | Security monitoring |
| Error type | `ValidationError` | Debugging |

### Redact before logging (may contain PII)

| Data | Redaction strategy |
|------|------------------|
| User message text | Hash or truncate; log length only in most cases |
| LLM response text | Log a hash + length; full content only in debug tier |
| Tool arguments | Redact known PII fields (email, name, phone, address) |
| Tool results | Summarize; never log raw API responses from external services |
| Conversation history | Never log full conversation; store separately with access controls |

### Never log (regardless of context)

| Data | Why |
|------|-----|
| Full credit card numbers | PCI DSS violation |
| Passwords / API keys | Obvious |
| Social Security / national ID numbers | GDPR/HIPAA |
| Full medical records | HIPAA |
| Authentication tokens or session cookies | Security risk |

---

## PII Redaction in Logs

Use Presidio (see Chapter 3) or a lightweight custom redactor as a middleware layer before any log statement:

```python
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

analyzer = AnalyzerEngine()
anonymizer = AnonymizerEngine()

def redact_pii_for_logging(text: str, language: str = "en") -> str:
    """Returns text with PII replaced by type tags for safe logging."""
    results = analyzer.analyze(text=text, language=language)
    if not results:
        return text

    anonymized = anonymizer.anonymize(
        text=text,
        analyzer_results=results,
        operators={
            "PERSON":        OperatorConfig("replace", {"new_value": "<PERSON>"}),
            "EMAIL_ADDRESS": OperatorConfig("replace", {"new_value": "<EMAIL>"}),
            "PHONE_NUMBER":  OperatorConfig("replace", {"new_value": "<PHONE>"}),
            "CREDIT_CARD":   OperatorConfig("replace", {"new_value": "<CARD>"}),
            "US_SSN":        OperatorConfig("replace", {"new_value": "<SSN>"}),
            "LOCATION":      OperatorConfig("replace", {"new_value": "<LOCATION>"}),
            "DATE_TIME":     OperatorConfig("replace", {"new_value": "<DATE>"}),
        },
    )
    return anonymized.text
```

### Structured field-level redaction (for dict/JSON logs)

```python
PII_FIELD_NAMES = {
    "email", "phone", "address", "name", "first_name", "last_name",
    "credit_card", "card_number", "ssn", "dob", "date_of_birth",
    "password", "token", "api_key", "secret",
}

def redact_dict(data: dict, redacted_value: str = "[REDACTED]") -> dict:
    def _redact(obj):
        if isinstance(obj, dict):
            return {
                k: redacted_value if k.lower() in PII_FIELD_NAMES else _redact(v)
                for k, v in obj.items()
            }
        if isinstance(obj, list):
            return [_redact(item) for item in obj]
        return obj
    return _redact(data)
```

---

## Logging Tiers

Define explicit tiers that control what level of detail is stored where:

```python
from enum import Enum

class LogTier(str, Enum):
    production = "production"   # No PII, no raw content, aggregated only
    debug      = "debug"        # Redacted content, for issue investigation
    audit      = "audit"        # Compliance-grade — access-controlled, encrypted

LOG_TIER = LogTier(os.environ.get("LOG_TIER", "production"))

def log_request(correlation_id: str, question: str, answer: str, metadata: dict):
    base_log = {
        "correlation_id": correlation_id,
        "question_length": len(question),
        "answer_length": len(answer),
        "abstained": metadata.get("abstained"),
        "latency_ms": metadata.get("latency_ms"),
        "cost_usd": metadata.get("cost_usd"),
    }

    if LOG_TIER == LogTier.debug:
        base_log["question_preview"] = redact_pii_for_logging(question[:200])
        base_log["answer_preview"] = redact_pii_for_logging(answer[:200])

    if LOG_TIER == LogTier.audit:
        # Encrypted, access-controlled storage — not standard application logs
        audit_store.write(encrypted={
            "correlation_id": correlation_id,
            "question": question,
            "answer": answer,
            "user_id": metadata.get("user_id"),
        })

    logger.info("request_complete", extra=base_log)
```

---

## Data Sent to External LLM APIs

When you call OpenAI, Anthropic, or any external provider, the data in the request is processed on their infrastructure. Understand what you're sending:

### What gets sent to the LLM API

```
- System prompt (your instructions — generally safe)
- User message (may contain PII if user typed it in)
- Retrieved document chunks (may contain PII from your knowledge base)
- Tool call results (may contain live customer data from your DB)
```

### Mitigations

1. **Anonymize user input before sending** (using Presidio at the input guardrail stage — see Chapter 3).
2. **Filter PII from retrieved chunks** during ingestion — never index documents containing raw PII.
3. **Use data processing agreements (DPAs)** with your LLM provider — required for GDPR compliance.
4. **Check your provider's data retention policy** — OpenAI retains API data for 30 days by default unless you opt out.

```python
# Always anonymize before sending to external LLM
def prepare_message_for_llm(user_message: str) -> str:
    return redact_pii_for_logging(user_message)
```

---

## Conversation Storage

When you store conversation history (for multi-turn chat), treat it as sensitive personal data:

```python
import hashlib

def pseudonymize_user_id(real_user_id: str, salt: str) -> str:
    """Replace real user IDs with a pseudonym for storage."""
    return hashlib.sha256(f"{salt}:{real_user_id}".encode()).hexdigest()[:16]

class ConversationStore:
    def save(self, real_user_id: str, conversation: list[dict]) -> str:
        pseudo_id = pseudonymize_user_id(real_user_id, SALT)
        conversation_id = str(uuid.uuid4())

        # Redact PII from all messages before persisting
        clean_messages = [
            {**msg, "content": redact_pii_for_logging(msg["content"])}
            for msg in conversation
        ]

        db.save_conversation(
            id=conversation_id,
            user_pseudo_id=pseudo_id,
            messages=clean_messages,
            created_at=datetime.utcnow(),
            expires_at=datetime.utcnow() + timedelta(days=30),  # retention policy
        )
        return conversation_id
```

---

## Data Retention and Deletion

Define retention periods for every data class and enforce them:

```python
RETENTION_POLICIES = {
    "request_logs":      30,   # days
    "conversation_history": 90,
    "eval_traces":       365,
    "audit_logs":        2 * 365,  # regulatory requirement
}

# Scheduled deletion job (run daily)
def enforce_retention_policies():
    from datetime import timedelta
    now = datetime.utcnow()
    for table, days in RETENTION_POLICIES.items():
        cutoff = now - timedelta(days=days)
        db.delete_older_than(table=table, before=cutoff)
        logger.info(f"Retention: deleted {table} records older than {cutoff.date()}")
```

### Right to erasure (GDPR Article 17)

Implement a user data deletion endpoint that removes all traces of a user:

```python
@app.delete("/users/{user_id}/data")
async def delete_user_data(user_id: str, requester: AuthenticatedUser):
    pseudo_id = pseudonymize_user_id(user_id, SALT)

    deleted_counts = {
        "conversations": db.delete_user_conversations(pseudo_id),
        "request_logs": db.delete_user_logs(pseudo_id),
        "eval_traces": db.delete_user_traces(pseudo_id),
    }

    logger.info("user_data_deleted", extra={
        "user_pseudo_id": pseudo_id,
        "deleted_counts": deleted_counts,
        "requested_by": requester.id,
    })

    return {"deleted": deleted_counts}
```

---

## Privacy Checklist

- [ ] PII is redacted from all application logs before writing.
- [ ] Tool arguments with PII fields are redacted before logging.
- [ ] User messages are anonymized before being sent to external LLM APIs.
- [ ] Retrieved documents are scanned for PII at ingestion time.
- [ ] Data retention periods are defined and enforced for every data class.
- [ ] A right-to-erasure endpoint exists and has been tested.
- [ ] DPAs are signed with all external LLM providers.
- [ ] Log access is restricted to minimum required roles.
- [ ] Conversation history is stored with pseudonymized user IDs.

---

## Further Reading

- [Microsoft Presidio](https://microsoft.github.io/presidio/)
- [OpenAI — Data privacy and residency](https://platform.openai.com/docs/models/data-usage-policies)
- [GDPR — Right to erasure](https://gdpr.eu/right-to-be-forgotten/)
- [OWASP — Sensitive data exposure](https://owasp.org/www-project-top-ten/2017/A3_2017-Sensitive_Data_Exposure)
