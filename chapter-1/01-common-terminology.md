# Common Terminology: LLMs and AI Engineering

A working vocabulary for the concepts you'll encounter across every chapter of this guide.

---

## Tokens

A **token** is the basic unit of text that a language model processes. A token is not exactly a word — it's a chunk of characters determined by the model's **tokenizer**.

- In English, 1 word ≈ 1–1.5 tokens on average.
- A whitespace, punctuation mark, or prefix like `"un"` can be its own token.
- The OpenAI tokenizer splits `"chatbot"` into 1 token, but `"unbelievable"` into 3.

**Why it matters:**
- Costs are billed per token (input + output).
- Context window limits are measured in tokens.
- Long inputs get **truncated** when they exceed the limit.

**Tools:** Use [Tiktokenizer](https://tiktokenizer.vercel.app/) to inspect how text gets tokenized.

---

## Embeddings

An **embedding** is a numerical vector (list of floating-point numbers) that represents the semantic meaning of a piece of text.

- Semantically similar texts produce vectors that are geometrically close in the embedding space.
- Example: the embeddings of `"dog"` and `"puppy"` will be closer to each other than to `"database"`.

**Key uses:**
- **Semantic search**: Find documents similar in meaning to a query.
- **Clustering**: Group related content.
- **RAG (Retrieval-Augmented Generation)**: Retrieve relevant context to feed into an LLM.

**Common models:** `text-embedding-3-small` (OpenAI), `nomic-embed-text` (Ollama), `all-MiniLM-L6-v2` (sentence-transformers).

---

## Inference

**Inference** is the process of running a trained model to generate output from an input. It's what happens every time you call an LLM API.

- **Training** modifies a model's weights (expensive, happens once or infrequently).
- **Inference** uses frozen weights to produce predictions (fast, happens on every request).

As an AI engineer, you'll almost exclusively work at the inference layer — calling pre-trained models via APIs or self-hosted servers.

---

## Training

**Training** is the process of adjusting a model's internal weights by exposing it to large datasets and optimizing a loss function.

Relevant variants:
| Type | Description |
|------|-------------|
| **Pre-training** | Training from scratch on massive text corpora (e.g. GPT-4, Llama). Done by labs. |
| **Fine-tuning** | Continuing training on a smaller, task-specific dataset. |
| **LoRA / QLoRA** | Parameter-efficient fine-tuning that updates only a small subset of weights. |
| **RLHF** | Reinforcement Learning from Human Feedback — used to align models with human preferences. |

For most engineers, fine-tuning (covered in the Appendix) is the closest you'll get to training.

---

## LLMs (Large Language Models)

**LLMs** are neural networks (typically based on the Transformer architecture) trained on vast text corpora to predict the next token. By doing this at scale, they develop emergent capabilities: reasoning, summarization, code generation, translation, etc.

Key properties relevant to engineering:
- **Probabilistic**: given the same input, they can produce different outputs.
- **Stateless**: they have no memory between API calls unless you explicitly pass history.
- **Context-bound**: they only "know" what is in the current context window.

Common providers: OpenAI (GPT-4o), Anthropic (Claude), Google (Gemini), Meta (Llama), Mistral.

---

## Context

The **context** (or **context window**) is the entire text the model can "see" at once when generating a response. It includes:

1. The **system prompt** (instructions, persona, rules).
2. The **conversation history** (prior turns).
3. The **current user message**.
4. Any **retrieved documents** (in RAG pipelines).
5. **Tool call results** (in agentic flows).

Context limits are measured in tokens. Common limits:
| Model | Context Window |
|-------|---------------|
| GPT-4o | 128K tokens |
| Claude 3.5 Sonnet | 200K tokens |
| Gemini 1.5 Pro | 1M tokens |

**What happens when context is full:** older messages are truncated or you receive an error. Explicit truncation strategies (e.g. sliding window, summarization) are needed in production.

---

## RAG (Retrieval-Augmented Generation)

**RAG** is an architectural pattern that improves LLM responses by retrieving relevant external information and injecting it into the context before generation.

```
User question
     │
     ▼
[Embed question]
     │
     ▼
[Search vector store] → retrieve top-k relevant chunks
     │
     ▼
[Build prompt: system + retrieved chunks + question]
     │
     ▼
[LLM generates answer grounded in retrieved context]
```

**Why RAG instead of fine-tuning?**
- LLMs have a knowledge cutoff date; RAG can use live data.
- Fine-tuning is expensive and slow to iterate; RAG is fast to update (just re-index documents).
- RAG provides citations — the source of each answer can be traced.

RAG is covered in depth in Chapters 2 and 3.

---

## Summary Table

| Term | One-line definition |
|------|---------------------|
| **Token** | The smallest text unit a model processes; billing and limits use token counts. |
| **Embedding** | A vector representing text meaning; enables semantic search. |
| **Inference** | Running a model to get output from input. |
| **Training** | Adjusting model weights on data; fine-tuning is the practical variant. |
| **LLM** | A large neural network that generates text token by token. |
| **Context** | Everything the model sees in one call; bounded by the context window. |
| **RAG** | Pattern that retrieves external documents and injects them into the LLM context. |

---

## Further Reading

- [Tiktokenizer](https://tiktokenizer.vercel.app/) — visualize tokenization interactively
- [OpenAI Tokenizer docs](https://platform.openai.com/tokenizer)
- [What are embeddings? (OpenAI)](https://platform.openai.com/docs/guides/embeddings)
- [Prompt Engineering Roadmap — LLM Fundamentals](https://roadmap.sh/prompt-engineering)
