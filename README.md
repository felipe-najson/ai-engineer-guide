Study Guide

AI Engineering and LLMs for  
Full Stack Engineers

December 2025

Version 1.0

# Introduction

This guide was developed to provide a practical and consistent learning path on AI Engineering and LLMs, focused on Full Stack Web profiles (Mid-Senior/Senior). In the current landscape, there is a high availability of resources and tutorials, but they frequently prioritize demonstrations ("demos") over production-oriented engineering practices. The goal of this document is to help close that gap, providing a plan that emphasizes reliability, control, measurement, and security when integrating probabilistic models within deterministic systems.

This is not an exhaustive guide. Its purpose is directional: it prioritizes concepts and practices with the highest return to accelerate internal adoption and facilitate the construction of robust solutions. Each person is expected to adapt the content to their context and product needs.

# Purpose and usage

It is recommended to follow the plan in order, week by week. Each week includes: (1) an objective, (2) the topics to learn, and (3) a project for practice and validation through GitHub deliverables. The guide is designed to favor applied learning: without a deliverable there is no objective validation of progress.

It is also recommended to supplement this material with additional resources (roadmaps, official documentation, courses, videos and technical articles). A useful starting point for expanding and locating concepts are the following roadmaps related to AI, LLMs and Agents from roadmap.sh:

- [Prompt Engineering Roadmap](https://roadmap.sh/prompt-engineering)
- [AI Engineer Roadmap](https://roadmap.sh/ai-engineer)
- [AI Agents Roadmap](https://roadmap.sh/ai-agents)

The following resources are recommended by the Marvik Full Stack Engineers community for deeper study:

- [Agentic AI Course](https://learn.deeplearning.ai/courses/agentic-ai/information)
- [AI Agents in LangGraph Course](https://www.deeplearning.ai/short-courses/ai-agents-in-langgraph/)
- [PyTorch for Deep Learning Course](https://learn.deeplearning.ai/specializations/pytorch-for-deep-learning-professional-certificate/information)

## Note on TypeScript (reference)

Although this guide is **Python-first** by alignment with common ecosystem practices — and learning Python is strongly recommended to properly integrate into the industry — it is also possible to consider TypeScript in implementations to consolidate product and UI experience (streaming, components, Next.js integration) in a single programming language. The conceptual equivalent for structured outputs and validation is Zod, and for web integration with streaming, using frontend-oriented SDKs is often practical.

The final choice should always respond to product needs and team capabilities, keeping reliability, control, measurement, and security as priorities. For almost all projects in this guide, the recommendation is to use FastAPI + Pydantic (Python). Its equivalent in the TypeScript ecosystem is Next.js Route Handlers / Node API + Zod.

# Chapter 1: LLM Primitives and Structured Outputs

## Weekly Objective

Build the foundations: make direct calls to an LLM and obtain reliable, strictly validated structured outputs (JSON), incorporating minimal resilience and observability practices.

### Topics to Learn

- Common terminology: tokens, embeddings, inference, training, RAG, LLMs, context, etc.
- LLM interaction primitives: roles (system/user), context, window limits and truncation.
- Sampling parameters: temperature vs top_p (scope and limitations).
- Structured outputs / JSON mode: real guarantees and common failures.
- Modeling and validation: Pydantic (types, enums, nested models, validators) or Zod (in TS).
- Error recovery strategies: invalid JSON, missing fields, incorrect types.
- Resilience: timeouts, retries with backoff, basic rate limiting.
- Costs and latency: token concepts and basic per-request caching.

### Suggested Roadmap

Consult the [Prompt Engineering Roadmap](https://roadmap.sh/prompt-engineering) for the **Sampling Parameters** (Temperature, Top-P) and **Structured Outputs** sections to complement the use of Pydantic/Zod. In the [AI Agents Roadmap](https://roadmap.sh/ai-agents) the **LLM Fundamentals** section, and in the [AI Engineer Roadmap](https://roadmap.sh/ai-engineer) the **Introduction** and **Pre-trained Models** sections.

### Project (GitHub): **"Text Classifier" Microservice**

In most enterprise systems, the first step in processing unstructured data is converting it into actionable categories for business logic. This microservice acts as an "intelligent gateway": it receives plain text (such as support emails, user comments, or error logs) and transforms it into a structured and validated output that the system can process deterministically.

**Interface Specifications (Contract):**

- **Endpoint:** POST /classify
- **Input (JSON):**
  - content: The plain text to analyze (string).
  - categories: A list of allowed categories (array of strings).
  - metadata: Optional additional information about the origin (object).
- **Output (JSON):**
  - category: The selected category (must match exactly with the list provided).
  - confidence: Confidence score between 0 and 1 (float).
  - reasoning: Brief explanation of why the LLM chose that category (string).

**Engineering Requirements**

- Strict Validation: All LLM responses must be validated against a schema (Pydantic in Python or Zod in TypeScript) before being returned to the client.
- Resilience: The service must implement timeouts, retries with exponential backoff, and explicit error handling (e.g. when the LLM returns invalid JSON).
- Security: Include an input sanitization layer to mitigate basic injections (Prompt Injection) before sending the text to the model.
- Observability: Each request must generate a correlation_id and structured logs including token consumption.
- README: The repository must document how to run the service locally, request examples, and the known limits of the model used.

**Technical Self-Validation:**

- Can I explain the technical difference between the system and user roles and how they affect model behavior?
- Do I understand when to use a temperature close to 0 versus higher values based on the use case (e.g. classification vs. writing)?
- Is my microservice capable of catching and handling a **Pydantic/Zod** validation exception when the LLM returns JSON with incorrect types?
- Did I implement a retry logic with _exponential backoff_ to handle rate limit errors (Rate Limits)?
- Can I identify token consumption and the correlation_id in the logs of each request?

# Chapter 2: RAG v1 - Operational Fundamentals

## Weekly Objective

Implement a functional RAG system with citations and an abstention policy when there is insufficient evidence.

### Topics to Learn

- Embeddings: semantic representation, limitations, and failure cases.
- Chunking: strategies (size, overlap, segmentation by document structure).
- Metadata: design of useful fields for filtering and traceability.
- Vector store in Postgres: pgvector, indexes, and similarity metrics.
  - We mention **Chroma** as a scalable alternative to **pgvector** when the document volume exceeds one million records.
- Retrieval: top-k, metadata filters, and thresholds.
- Prompting for RAG: context as data (delimitation), separation of instructions and evidence.
- Grounding: citations, minimum evidence, and rules for "no response" when appropriate.

### Suggested Roadmap

Follow the Embeddings and Vector Databases nodes of the [AI Agents Roadmap](https://roadmap.sh/ai-agents) to understand the theory behind pgvector.

### Project (GitHub): **RAG "Ask our docs" (v1)**

Organizations waste a lot of time searching for information in internal technical documents. This microservice solves that problem by implementing a basic retrieval pipeline: it receives a question, searches for the most relevant fragments in a vector database, and generates a grounded response.

**Interface Specifications (Contract):**

- **Endpoint:** POST /ask
- **Input (JSON):**
  - question: The user's query (string).
  - collection_name: The document set to search in (string).
- **Output (JSON):**
  - answer: The generated response based on the documents (string).
  - sources: List of fragments used with their metadata (array of objects with id and path).

**Engineering Requirements:**

- **Abstention Policy:** If there is insufficient evidence in the documents, the model must respond with a predefined "I don't have enough information" message.
- **Vector Persistence:** Mandatory use of **pgvector** in Postgres for embedding storage.
- **Python-first Implementation:** Ideally with LlamaIndex (although it can also be done in TypeScript - Prisma/Drizzle + [LangChain.js](http://langchain.js)).

**Technical Self-Validation:**

- Am I able to justify the choice of a specific chunking strategy (e.g. fixed size vs. by structure) based on the document type?
- Do I understand how semantic search works in pgvector and the difference between similarity metrics (e.g. cosine distance)?
- Does my system correctly return the citations (IDs/Paths) of the documents used to generate the response?
- Does the model consistently abstain from answering when the question is unrelated to the provided documents?
- Can I explain why a similarity threshold that is too low can induce hallucinations in a RAG?

# Chapter 3: RAG v2 - Quality, Retrieval, and Evaluation

## Weekly Objective

Increase precision, reduce hallucinations, and establish active control layers (Guardrails) to ensure responses are safe, relevant, and strictly based on evidence.

### Topics to Learn

- Reranking: concepts, motivation, and pipeline integration.
- Query rewriting/expansion: generating more effective queries for retrieval.
- Input Guardrails:
  - Topic filters: Ensure the query is relevant to the business domain.
  - Jailbreak detection and advanced Prompt Injection in the RAG context.
  - PII Anonymization (Sensitive Information): Filtering personal data before sending it to the model.
- Output Guardrails:
  - Groundedness/Faithfulness: Real-time validation that the response does not contain invented information outside the retrieved context.
  - Response relevance: Ensuring the model actually answers the user's question and does not evade it.
  - Format control: Enforcing the required JSON or markdown structure through programmatic validation (via Guardrails AI, NeMo, or custom logic).
- Hybrid retrieval: combination of semantic and keyword (when applicable).
- Routing: strategy decision (RAG vs tools vs direct response).
- Retrieval evaluation: recall@k, MRR, coverage, and "answerability".
- Golden set: construction and versioning of dataset (150-300 questions).
- Automated evals: deterministic checks (format, citations) + LLM-as-a-judge with criteria.

### Suggested Roadmap

Study the Model Evaluation node of the [AI Engineer Roadmap](https://roadmap.sh/ai-engineer) to compare metrics like Recall@k with the results of your Golden Sets.

Also review the documentation of [**Guardrails AI**](https://www.guardrailsai.com/docs) or [**NeMo Guardrails**](https://docs.nvidia.com/deeplearning/nemo/guardrails/index.html) to understand the implementation of safety rails.

### Project (GitHub): **RAG service (v2) with reproducible evaluation**

The v1 system is functional but prone to hallucinations and out-of-domain queries. This version improves precision through search refinement techniques and adds a "safety rails" (Guardrails) layer to ensure safe and relevant responses.

**Interface Specifications (Contract):**

- **Endpoint:** POST /ask-pro
- **Input (JSON):**
  - question: The user's query (string).
  - debug_mode: Whether evaluation metrics should be included in the response (boolean).
- **Output (JSON):**
  - answer: Refined and validated response (string).
  - guardrails_status: Result of the input and output filters (object: passed, triggered_rules).
  - metrics: (Optional) Latency and _groundedness_ score.

**Engineering Requirements:**

- **Active Control Layer:** Implement at least two output guardrails to detect hallucinations and one input filter to reject out-of-domain topics (e.g. politics).
- **Automated Evaluation:** "One-command" pipeline that quantitatively compares v2 against v1 using a _Golden Set_ of 30-50 questions.

**Technical Self-Validation:**

- Do I understand why _Reranking_ is crucial after an initial vector search to improve precision?
- Can I explain how an _Input Guardrail_ protects my system against _Jailbreak_ attempts or out-of-domain topics?
- Have I validated in real time the "Faithfulness" (_Groundedness_) of a response using tools like **Guardrails AI** or **NeMo**?
- Do I have a _Golden Set_ of questions and am I able to run a "one-command" evaluation to get metrics like _Recall@k_?
- Can I quantitatively compare whether changes in the prompt or parameters improved or worsened my v2 system relative to v1?

# Chapter 4: Tool Calling with Contracts and Controls

## Weekly Objective

Integrate tools (DB/APIs/utilities) via tool/function calling with clear contracts, strict validation, auditing, and operational limits (steps/tokens/timeout), with deny-by-default.

### Topics to Learn

- Tool/function calling: tool definition via schemas and robust parsing.
- Tool design: contracts (inputs/outputs), interface stability, simple versioning.
- Idempotency and side effects: differentiation between read-only and write; protection mechanisms.
- Controls: allowlist, context-based permissions, and "deny by default".
- Orchestration: controlled loop with max steps, max tokens/cost, and stop conditions.
- Minimal observability: logging of tool calls (inputs/outputs), errors, and results.
- Fallbacks: strategies for failures (retries, alternatives, and safe responses).

### Suggested Roadmap

In the [AI Agents Roadmap](https://roadmap.sh/ai-agents), review the Acting / Tool Invocation node to deepen your understanding of tool interface design.

### Project (GitHub): **Assistant with 3 tools and budgets**

An isolated LLM cannot take actions. This project builds an assistant for a retail platform that can query real inventories, calculate complex prices, and search for external information — all under strict security and cost controls.

**Interface Specifications (Contract):**

- **Endpoint:** POST /assistant/chat
- **Input (JSON):**
  - message: User instruction that requires the use of tools (string).
  - user_metadata: User permissions and context (object).
- **Output (JSON):**
  - response: Final response after tool execution (string).
  - execution_log: Detail of which tools were called and their results (array of objects).

**Engineering Requirements:**

- **Budget Control:** Configure a maximum number of steps (_max steps_) and a token/cost limit per request to avoid infinite loops or excessive spending.
- **Deny-by-default:** Tools (DB, HTTP) must operate under a whitelist of allowed permissions and domains.

**Technical Self-Validation:**

- Are my tool definitions (_Tool Schemas_) clear enough for the LLM to understand when and how to call them?
- Did I implement protection mechanisms to prevent tools with "side effects" (writes) from executing without validation?
- Does my code detect and break an infinite loop of tool calls through max_steps control?
- Do I log the detailed input and output of each tool to facilitate auditing and debugging?
- Do I use a "Deny-by-default" policy to restrict the assistant's access to unauthorized resources?

# Chapter 5: Deterministic Workflows (State Machines)

## Weekly Objective

Build a controlled and verifiable multi-step process, avoiding non-deterministic autonomous agents.

### Topics to Learn

- Orchestration patterns: Router→specialists, Planner/Executor, ReAct (with limits).
- Explicit state: state object design, persistence, and versioning.
- Per-node validation: schemas per stage and quality per step.
- Stop conditions: max steps, lack-of-progress detection, quality gates.
- Recovery: per-node retries, fallbacks, and "manual review" paths.
- LangGraph: nodes, edges, transitions, and execution.

### Suggested Roadmap

Review **Agent Architectures** and the **ReAct pattern** in the [AI Agents Roadmap](https://roadmap.sh/ai-agents) to understand how LangGraph helps structure these cycles.

### Project (GitHub): **Controlled research workflow**

Autonomous agents tend to be erratic. This project implements a "Research Analyst" that follows a series of strict and verifiable steps: from data retrieval to drafting and final review of a technical report.

**Interface Specifications (Contract):**

- **Endpoint:** POST /research
- **Input (JSON):**
  - topic: The topic to research (string).
- **Output (JSON):**
  - final_report: The drafted document with verified citations (string).
  - workflow_trace: Log of the states the machine went through (array of states: retrieving, extracting, writing, reviewing).

**Engineering Requirements:**

- **Per-Node Validation:** Each stage of the flow must validate its output against a schema before moving to the next (State Machine).
- **Native Orchestration:** Use of **LangGraph** ideally with Python (although **XState/**[**LangGraph.js**](http://langgraph.js) in TypeScript can also be used) to handle transition logic and state persistence.

**Technical Self-Validation:**

- Can I explain the advantage of a **State Machine** over a fully autonomous agent in terms of reliability?
- Does my state object (_State Object_) correctly persist the necessary information between the different stages of the flow?
- Have I defined clear stop conditions that detect when the flow is not progressing?
- Does each workflow node validate its input and output against a strict contract before moving to the next step?
- Am I able to visualize the execution graph (nodes and edges) of my controlled research?

# Chapter 6: LLMOps, Security, and Deployments

## Weekly Objective

Operate a system with production standards: end-to-end traceability, metrics, continuous evaluation, security, and deployment with controls.

### Topics to Learn

- End-to-end tracing: request → retrieval → prompt → tool calls → output (correlation ids).
- Operational metrics: p50/p95 latency, cost per request, tool-fail rate, abstention rate.
- Continuous evals: regression tests in CI using the golden set.
- Security (prompt injection in RAG): strict separation of instructions and data, delimitation, allowlists, deny by default.
- Privacy: logging criteria (what to log and what not to), handling of sensitive data.
- Service protection: per-user rate limiting, quotas, anti-abuse controls.
- Deployment: staging, feature flags, per-environment configuration, and rollback.

### Suggested Roadmap

Explore the AI Safety and Ethics section of the [Prompt Engineering Roadmap](https://roadmap.sh/prompt-engineering) to strengthen your test suite against Prompt Injection.

### Project (GitHub): **Hardening + Observability + Deploy**

This final project consists of bringing the Chapter 5 Workflow to a production-grade standard, implementing full traceability, operational metrics monitoring, and a CI/CD pipeline that ensures no update degrades service quality.

**Interface Specifications (Contract):**

- **Headers:** Requires mandatory X-Correlation-ID for tracing.
- **Input/Output:** Maintains the Chapter 5 contract but adds telemetry metadata.

**Engineering Requirements:**

- **Cloud-Agnostic Tracing:** Integrate **LangSmith**, **OTel**, or **Langfuse** running on Docker to trace each step of the chain (prompt -> tool -> output).
- **Metrics Dashboard:** Visualization of p95 latency, cost per request, and abstention rate.
- **CI Pipeline with Evals:** Automate regression tests in the deployment process to validate that changes do not introduce hallucinations or prompt injections.

**Technical Self-Validation:**

- Can I trace a complete request from the initial prompt to the final output using a _trace_ in **Langfuse/LangSmith**?
- Do I know how to identify bottlenecks by measuring p95 latency in my AI pipeline?
- Have I implemented an automated test suite that detects _Prompt Injection_ attempts before each deployment?
- Does my system hide or anonymize sensitive data (PII) in production logs in accordance with privacy policies?
- Does the CI/CD pipeline block a deployment if _Regression Tests_ show a drop in response quality?

# Appendix: Specialization and Own Models

## Objective

Transition from an API consumer to an architect of sovereign and optimized AI solutions.

This block is designed for engineers who have completed the 6-week cycle and are looking to optimize infrastructure or specialize models.

## 1\. Fine-tuning and Specialized Models

- Adaptation Techniques: When RAG is not enough and LoRA / QLoRA is required to adjust model behavior or domain knowledge.
- Context Handling: Strategies for Deep Context (e.g. LongRoPE) and handling extended windows beyond basic truncation.
- Multimodal AI: Integration of vision and audio models in engineering pipelines.

## 2\. Infrastructure and Model Hosting (Self-Hosting)

- Inference Servers: Use of vLLM and TGI to optimize throughput in production.
- Local Development: Use of Ollama for rapid prototyping without network latency or API costs.
- Cost Optimization: Batching and semantic caching strategies to reduce operational spending.

## 3\. Agent Ecosystem and Enterprise Observability

- Multi-Agent Systems: Orchestration of complex graphs where multiple agents collaborate (specialists vs. generalists).
- Advanced Observability: Integration with LangSmith for fine-grained debugging and OpenTelemetry (OTel) for traceability compatible with traditional infrastructure standards.
