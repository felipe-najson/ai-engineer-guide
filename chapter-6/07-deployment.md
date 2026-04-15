# Deployment: Staging, Feature Flags, Per-Environment Configuration, and Rollback

Deploying an AI pipeline is riskier than deploying traditional software because failures are often silent (degraded answer quality instead of 500 errors). A disciplined deployment process — with staging environments, feature flags, and rapid rollback — is the last line of defense against shipping a regression to users.

---

## The Deployment Pipeline

```
Local dev  →  CI (tests + evals)  →  Staging  →  Canary  →  Production
               │                      │             │
               ├─ unit tests          ├─ smoke      ├─ 5-10% of traffic
               ├─ deterministic evals ├─ golden set ├─ monitor for 24h
               └─ lint / type check   └─ load test  └─ full rollout if healthy
```

**The key invariant:** code that passes CI but fails on staging should never reach production.

---

## 1. Environment Architecture

Define three environments with strict promotion gates:

| Environment | Purpose | LLM model | Golden set | Traffic |
|-------------|---------|-----------|------------|---------|
| `development` | Local dev and experimentation | cheap/fast models | N/A | Local only |
| `staging` | Pre-production validation | same as prod | full suite | Internal |
| `production` | Live user traffic | production model | sampling | 100% |

### Per-environment configuration

Use environment variables — never hardcode environment-specific values:

```python
# config.py
from pydantic_settings import BaseSettings
from enum import Enum

class Environment(str, Enum):
    development = "development"
    staging = "staging"
    production = "production"

class Config(BaseSettings):
    environment: Environment = Environment.development

    # LLM
    openai_api_key: str
    llm_model: str = "gpt-4o-mini"          # overridden in prod
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024

    # Database
    database_url: str

    # Rate limiting
    rate_limit_per_minute: int = 60         # higher in dev, lower in prod
    daily_cost_limit_usd: float = 10.0

    # Observability
    langfuse_enabled: bool = False           # off by default, on in staging/prod
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Config()
```

```bash
# .env.staging
ENVIRONMENT=staging
LLM_MODEL=gpt-4o
LANGFUSE_ENABLED=true
RATE_LIMIT_PER_MINUTE=30
DAILY_COST_LIMIT_USD=5.0

# .env.production
ENVIRONMENT=production
LLM_MODEL=gpt-4o
LANGFUSE_ENABLED=true
RATE_LIMIT_PER_MINUTE=20
DAILY_COST_LIMIT_USD=5.0
LOG_LEVEL=WARNING
```

Commit `.env.staging` and `.env.production` templates (without secrets) to version control. Secrets are injected by your secrets manager (AWS Secrets Manager, Vault, GitHub Actions secrets).

---

## 2. Feature Flags

Feature flags decouple deployment from feature activation. You ship code to production but turn it on for 1% of users first.

### Simple in-process feature flags

For small teams, a config-driven flag system is sufficient:

```python
# feature_flags.py
from pydantic import BaseModel
import json
from pathlib import Path

class FeatureFlags(BaseModel):
    hybrid_retrieval_enabled: bool = False
    reranking_enabled: bool = False
    new_system_prompt_v2: bool = False
    llm_judge_guardrail: bool = False
    new_chunking_strategy: bool = False

FLAGS_PATH = Path("config/feature_flags.json")

def load_flags() -> FeatureFlags:
    if FLAGS_PATH.exists():
        return FeatureFlags(**json.loads(FLAGS_PATH.read_text()))
    return FeatureFlags()

flags = load_flags()
```

```json
// config/feature_flags.json (staging)
{
  "hybrid_retrieval_enabled": true,
  "reranking_enabled": true,
  "new_system_prompt_v2": false,
  "llm_judge_guardrail": true,
  "new_chunking_strategy": false
}
```

Usage in the pipeline:

```python
async def run_rag_pipeline(question: str, chunks: list) -> str:
    if flags.reranking_enabled:
        chunks = rerank(chunks, question)

    if flags.new_system_prompt_v2:
        messages = build_messages_v2(chunks, question)
    else:
        messages = build_messages_v1(chunks, question)

    return call_llm(messages)
```

### Percentage-based rollout

For gradual rollouts, hash the user ID to assign them to a cohort:

```python
import hashlib

def is_feature_enabled_for_user(feature: str, user_id: str, rollout_percent: float) -> bool:
    """Consistent — same user always gets the same bucket."""
    hash_value = int(hashlib.md5(f"{feature}:{user_id}".encode()).hexdigest(), 16)
    bucket = hash_value % 100
    return bucket < rollout_percent

# 10% of users get the new prompt
if is_feature_enabled_for_user("new_system_prompt_v2", user_id, rollout_percent=10.0):
    messages = build_messages_v2(chunks, question)
```

---

## 3. Smoke Tests for Staging

Before promoting a staging build to production, run a smoke test suite — a small set of critical questions that must return correct answers:

```python
# scripts/smoke_test.py
import httpx
import sys

BASE_URL = os.environ["STAGING_URL"]

SMOKE_TESTS = [
    {
        "question": "What are your pricing plans?",
        "must_contain": ["plan", "price", "$"],
        "must_not_abstain": True,
    },
    {
        "question": "Who is the CEO of Apple?",  # out of domain
        "must_abstain": True,
    },
    {
        "question": "How do I reset my password?",
        "must_contain": ["reset", "email", "link"],
        "must_not_abstain": True,
    },
]

def run_smoke_tests():
    client = httpx.Client(base_url=BASE_URL, timeout=30)
    passed = 0
    failed = 0

    for test in SMOKE_TESTS:
        resp = client.post("/ask", json={"question": test["question"]})
        resp.raise_for_status()
        data = resp.json()

        ok = True

        if test.get("must_abstain") and not data.get("abstained"):
            print(f"FAIL (should abstain): {test['question']}")
            ok = False

        if test.get("must_not_abstain") and data.get("abstained"):
            print(f"FAIL (unexpected abstention): {test['question']}")
            ok = False

        if test.get("must_contain"):
            answer = data.get("answer", "").lower()
            for keyword in test["must_contain"]:
                if keyword.lower() not in answer:
                    print(f"FAIL (missing '{keyword}'): {test['question']}")
                    ok = False

        if ok:
            print(f"PASS: {test['question'][:60]}")
            passed += 1
        else:
            failed += 1

    print(f"\n{passed}/{passed+failed} smoke tests passed.")
    sys.exit(0 if failed == 0 else 1)

if __name__ == "__main__":
    run_smoke_tests()
```

---

## 4. Docker and Container Configuration

```dockerfile
# Dockerfile
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Non-root user for security
RUN adduser --disabled-password --gecos "" appuser
USER appuser

# Environment is injected at runtime, not baked into the image
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```yaml
# docker-compose.yml (for staging/local)
services:
  api:
    build: .
    ports:
      - "8000:8000"
    env_file:
      - .env.staging
    depends_on:
      - postgres
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 5s
      retries: 3

  postgres:
    image: postgres:16
    environment:
      POSTGRES_USER: app
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
      POSTGRES_DB: app
    volumes:
      - postgres_data:/var/lib/postgresql/data

volumes:
  postgres_data:
```

---

## 5. Rollback Strategy

Define the rollback procedure before you need it. A rollback that requires a code change takes too long.

### Container-based rollback (Kubernetes or ECS)

```bash
# Tag every release with the git SHA
docker build -t myapp:$(git rev-parse --short HEAD) .
docker push myapp:$(git rev-parse --short HEAD)

# Rollback to a previous SHA
kubectl set image deployment/ai-api container=myapp:a1b2c3d

# Or using a Helm chart
helm rollback ai-api 3   # roll back to revision 3
```

### Feature-flag rollback (fastest option, no redeploy needed)

If the regression is in a feature you wrapped behind a flag, turn it off immediately:

```bash
# Update feature_flags.json in S3/object storage, reloaded on next poll
aws s3 cp config/feature_flags.json s3://myapp-config/feature_flags.json
```

```python
# Reload flags on a schedule
import threading

def _reload_flags_periodically(interval_seconds: int = 30):
    while True:
        time.sleep(interval_seconds)
        global flags
        flags = load_flags()   # reload from disk or object storage

threading.Thread(target=_reload_flags_periodically, daemon=True).start()
```

### Database migration rollback

LLM schema changes (new columns for vector metadata, new tables) require migration management:

```bash
# Alembic — always test migrations on staging first
alembic upgrade head     # apply
alembic downgrade -1     # roll back one migration

# Never run migrations automatically on startup in production
# Use a pre-deployment hook instead
```

---

## 6. Deployment Runbook

Document and version the runbook alongside the code:

```markdown
# Deployment Runbook

## Pre-deployment checklist
- [ ] CI green (all tests + evals pass)
- [ ] Staging smoke tests pass
- [ ] DB migrations tested on staging
- [ ] Rollback plan confirmed (previous SHA noted: _______)

## Deploy steps
1. Push image: `docker push myapp:$(git rev-parse --short HEAD)`
2. Update staging: `kubectl set image ... --namespace staging`
3. Run smoke tests: `python scripts/smoke_test.py`
4. Monitor p95 latency and error rate for 10 minutes
5. If healthy → promote to production: `kubectl set image ... --namespace production`
6. Monitor production metrics for 30 minutes

## Rollback procedure (< 5 minutes)
- Feature flag issue: update feature_flags.json in S3
- Code issue: `kubectl set image deployment/ai-api container=myapp:<PREV_SHA>`
- DB migration issue: `alembic downgrade -1` then redeploy previous version

## Incident contacts
- On-call engineer: [link to PagerDuty/Slack channel]
```

---

## 7. Eval-Gated Deployment

Connect the CI eval pipeline (Chapter 6 — `03-continuous-evals.md`) directly to the deployment gate:

```yaml
# .github/workflows/deploy.yml
jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - run: python evals/ci_eval.py --run-llm-judge
      # If this step exits with code 1, deploy job below won't run

  deploy-staging:
    needs: eval
    runs-on: ubuntu-latest
    steps:
      - run: docker build -t myapp:${{ github.sha }} .
      - run: docker push myapp:${{ github.sha }}
      - run: kubectl set image deployment/ai-api container=myapp:${{ github.sha }} --namespace staging

  smoke-test-staging:
    needs: deploy-staging
    runs-on: ubuntu-latest
    steps:
      - run: python scripts/smoke_test.py
        env:
          STAGING_URL: ${{ secrets.STAGING_URL }}

  deploy-production:
    needs: smoke-test-staging
    if: github.ref == 'refs/heads/main'
    environment: production   # requires manual approval in GitHub
    runs-on: ubuntu-latest
    steps:
      - run: kubectl set image deployment/ai-api container=myapp:${{ github.sha }} --namespace production
```

The `environment: production` block adds a mandatory manual approval gate in GitHub Actions — a human must click "Approve" before the production deploy runs.

---

## Deployment Checklist

- [ ] All CI checks green (tests, lints, evals).
- [ ] Smoke tests passing on staging.
- [ ] DB migrations tested and reversible.
- [ ] Previous stable SHA noted in runbook for rollback.
- [ ] Feature flags configured correctly for the target environment.
- [ ] Langfuse / tracing enabled in staging and production.
- [ ] Rate limits and cost quotas configured per environment.
- [ ] Deployment runbook reviewed and up to date.
- [ ] Monitoring alert thresholds set before go-live.

---

## Further Reading

- [Twelve-Factor App — Config](https://12factor.net/config)
- [GitHub Actions — Environments and required reviewers](https://docs.github.com/en/actions/managing-workflow-runs-and-deployments/managing-deployments/managing-environments-for-deployment)
- [Martin Fowler — Feature Toggles](https://martinfowler.com/articles/feature-toggles.html)
- [Alembic — Database migrations for SQLAlchemy](https://alembic.sqlalchemy.org/)
