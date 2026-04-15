# Sampling Parameters: Temperature, Top-P, and Top-K

LLMs don't deterministically pick the single "best" next token — they sample from a probability distribution. Sampling parameters control the shape of that distribution, directly affecting output variability, creativity, and reliability.

---

## How Token Sampling Works

After the model computes a probability for every token in its vocabulary, it must pick one. The raw output is a vector of **logits**, converted to probabilities via softmax. Sampling parameters modify this distribution before the final pick.

```
Raw logits → softmax → probability distribution → [sampling strategy] → chosen token
```

The three most common sampling parameters are **temperature**, **top_p**, and **top_k**.

---

## Temperature

**Temperature** scales the logit distribution before softmax, controlling how "sharp" or "flat" the probability distribution becomes.

| Temperature | Effect                      | Distribution shape      |
| ----------- | --------------------------- | ----------------------- |
| `0.0`       | Greedy / near-deterministic | Winner takes almost all |
| `0.2–0.4`   | Low variance, focused       | Sharp peak              |
| `0.7–1.0`   | Balanced                    | Moderate spread         |
| `1.5–2.0`   | High variance, creative     | Flat / chaotic          |

### Intuition

- **Low temperature (→ 0):** The most probable token wins almost every time. Outputs are consistent and predictable, but can feel repetitive or rigid.
- **High temperature (→ 2):** Unlikely tokens get boosted. Outputs are diverse and creative but may be incoherent or factually wrong.

### When to use what

| Use case                                | Recommended temperature |
| --------------------------------------- | ----------------------- |
| Classification, extraction, JSON output | `0.0` – `0.2`           |
| Summarization, Q&A                      | `0.2` – `0.5`           |
| Chatbots, assistants                    | `0.5` – `0.8`           |
| Creative writing, brainstorming         | `0.8` – `1.2`           |
| Poetry, highly creative tasks           | `1.0` – `1.5`           |

```python
# Classification task — deterministic output preferred
response = client.chat.completions.create(
    model="gpt-4o",
    temperature=0.0,
    messages=[...]
)

# Creative writing — embrace variability
response = client.chat.completions.create(
    model="gpt-4o",
    temperature=1.1,
    messages=[...]
)
```

### Important caveat: temperature ≠ accuracy

Setting temperature to `0` does **not** make a model correct. It makes it consistent. A model that is confidently wrong at `temperature=0` will be consistently wrong.

---

## Top-P (Nucleus Sampling)

**Top-P** (also called nucleus sampling) takes a different approach: instead of scaling all probabilities, it limits sampling to the **smallest set of tokens whose cumulative probability ≥ P**.

- `top_p=1.0` → use the full vocabulary (no restriction).
- `top_p=0.9` → sample only from tokens that together account for 90% of probability mass.
- `top_p=0.1` → very narrow nucleus, only the most likely tokens.

### Intuition

Top-P is adaptive. If the model is very confident (one token has 95% probability), `top_p=0.9` effectively selects only that token. If the model is uncertain, a wider set is included. This makes it more robust than temperature across different contexts.

### When to use what

| Use case                   | Recommended top_p |
| -------------------------- | ----------------- |
| Factual, structured output | `0.1` – `0.5`     |
| General-purpose chat       | `0.9` – `1.0`     |
| Creative tasks             | `0.95` – `1.0`    |

---

## Top-K

**Top-K** restricts sampling to the **K most probable tokens** at each step, discarding everything else regardless of their probability. It is a hard cutoff, unlike top_p's adaptive threshold.

### How it works

Given the full vocabulary probability distribution, top_k keeps only the top K candidates and renormalizes their probabilities to sum to 1 before sampling.

```
Full distribution (50,000+ tokens):
  "billing"  → 35%
  "shipping" → 28%
  "returns"  → 18%
  "payment"  → 10%
  "other"    →  5%
  ... (remaining 49,995 tokens share 4%)

With top_k=3: keep only ["billing", "shipping", "returns"], renormalize to 100%, sample.
With top_k=1: always pick "billing" (greedy decoding).
```

### top_k vs top_p: the key difference

|                         | top_k                                    | top_p                                      |
| ----------------------- | ---------------------------------------- | ------------------------------------------ |
| Cutoff type             | Fixed number of tokens                   | Variable — based on cumulative probability |
| When model is confident | May still include low-probability tokens | Shrinks nucleus automatically              |
| When model is uncertain | May be too narrow                        | Expands nucleus to cover more options      |
| Behavior                | Rigid                                    | Adaptive                                   |

**Example:** With `top_k=50`:

- If the model is very confident (top token = 90% probability), it still keeps 49 other low-probability tokens in the pool — potentially adding noise.
- With `top_p=0.9`, only the token with 90% probability would be in the nucleus, making top_p smarter in this scenario.

This is why **top_p is generally preferred over top_k** for modern LLM APIs. Top_k is more common in local/open-source model inference engines (e.g. Ollama, llama.cpp, vLLM).

### When to use top_k

| Use case                        | Recommended top_k  |
| ------------------------------- | ------------------ |
| Greedy / deterministic decoding | `1`                |
| Focused, low-variance output    | `10` – `40`        |
| General generation              | `40` – `100`       |
| Maximum diversity               | `500`+ or disabled |

### top_k in practice (Ollama / local models)

```python
import ollama

response = ollama.chat(
    model="llama3.1",
    options={
        "temperature": 0.7,
        "top_k": 40,      # keep top 40 candidates
        "top_p": 0.9,     # then apply nucleus filter on those 40
    },
    messages=[
        {"role": "user", "content": "Write a haiku about software bugs."},
    ],
)
print(response["message"]["content"])
```

> When both `top_k` and `top_p` are set, `top_k` is applied first (hard cutoff), then `top_p` further narrows the remaining candidates. In OpenAI's API, `top_k` is not exposed — use `top_p` instead.

---

## Comparing All Three Parameters

| Parameter     | Mechanism                        | Cutoff type     | Adaptive? | OpenAI API? | Local models? |
| ------------- | -------------------------------- | --------------- | --------- | ----------- | ------------- |
| `temperature` | Scales logit distribution        | None            | No        | ✓           | ✓             |
| `top_p`       | Cumulative probability threshold | Soft (variable) | Yes       | ✓           | ✓             |
| `top_k`       | Hard count of top tokens         | Hard (fixed)    | No        | ✗           | ✓             |

---

## Temperature vs Top-P vs Top-K: Which to Use?

**General recommendation:**

- For production systems with structured output: `temperature=0`, `top_p=1.0`, no `top_k`.
- For creative tasks on cloud APIs: increase `temperature`; leave `top_p=1.0`.
- For local models (Ollama, vLLM): set `top_k=40` as a reasonable default alongside `top_p`.
- Avoid tuning all three simultaneously — it becomes nearly impossible to reason about the combined effect.

---

## Other Sampling Parameters (Reference)

| Parameter           | What it does                                                                                      |
| ------------------- | ------------------------------------------------------------------------------------------------- |
| `frequency_penalty` | Reduces likelihood of tokens based on how often they've appeared. Reduces repetition.             |
| `presence_penalty`  | Penalizes tokens that have appeared at all (regardless of frequency). Encourages topic diversity. |
| `seed`              | Sets a random seed for reproducibility (not fully deterministic across model updates).            |

---

## Practical Example: Classifier vs Writer

```python
from openai import OpenAI

client = OpenAI()

def classify(text: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o",
        temperature=0.0,      # deterministic
        top_p=1.0,
        messages=[
            {"role": "system", "content": "Classify the sentiment: positive, negative, or neutral. Reply with one word only."},
            {"role": "user",   "content": text},
        ],
    )
    return response.choices[0].message.content.strip()


def write_tagline(product: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o",
        temperature=1.0,      # creative
        top_p=1.0,
        messages=[
            {"role": "system", "content": "Write a short, catchy marketing tagline."},
            {"role": "user",   "content": f"Product: {product}"},
        ],
    )
    return response.choices[0].message.content.strip()
```

---

## Key Takeaways

- **Temperature controls randomness** by scaling the probability distribution.
- **Top-P controls vocabulary breadth** adaptively by restricting sampling to the nucleus (cumulative probability threshold).
- **Top-K controls vocabulary breadth** with a hard cutoff of the N most probable tokens — applied before top_p when both are set.
- For structured, reliable outputs (classification, extraction, JSON): use `temperature=0`.
- For creative tasks on cloud APIs: increase temperature; leave top_p at 1.0.
- For local models: `top_k=40` + `top_p=0.9` is a common sensible default.
- Neither parameter compensates for poor prompts or insufficient model capability.

---

## Further Reading

- [Prompt Engineering Roadmap — Sampling Parameters](https://roadmap.sh/prompt-engineering)
- [OpenAI API Reference — temperature and top_p](https://platform.openai.com/docs/api-reference/chat/create)
- [Hugging Face — How do LLMs generate text?](https://huggingface.co/blog/how-to-generate)
