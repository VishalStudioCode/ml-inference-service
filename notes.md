# Notes

Conceptual notes for this project. One `##` section per topic; append as new
steps introduce new concepts. (Primary notes are in the physical notebook; this
is the searchable backup / reference.)

---

## Text generation — the decoding loop

### Core mental model
- An LLM is a **next-token predictor**. Input: a sequence of token ids. Output:
  a score for *every* token in the vocabulary, for "what comes next."
- Generated text = that one operation run in a **loop**, feeding each pick back in.
- **Toy vocab** used in the examples below:
  `0=the  1=cat  2=sat  3=dog  4=<eos>`. Prompt `"the cat"` → ids `[0, 1]`.
- distilgpt2 real numbers: vocab_size = **50257**, hidden_size = **768**,
  layers = 6, context window = 1024 tokens.

### 1. Tokenization
- Text ↔ integers via a fixed vocabulary.
- Sub-word units, not words: `"tokenization"` → `["token", "ization"]`.
- `encode`: text → ids. `decode`: ids → text.
- Limits are measured in **tokens**, not characters or words.

### 2. Forward pass → hidden states → logits

Two stages inside one forward pass:

**(a) Transformer layers → a hidden state per position.**
- Feed ids `[0, 1]`. After the transformer stack, each position has a vector of
  `hidden_size` floats (distilgpt2: **768**). Call them `h0`, `h1`.
- `h1` = the model's compressed understanding of the sequence *up to and
  including* position 1 — "I've read 'the cat', here's everything I've figured
  out, packed into 768 numbers."

**(b) Final layer (`lm_head`) → logits.**
- `lm_head` is a single matrix `W` of shape `[hidden_size, vocab_size]` =
  `[768, 50257]`.
- `logits = h1 @ W`  → `(768) · (768 × 50257)` → `(50257)` numbers.
- Each output number = **dot product** of `h1` with one column of `W`. Column *j*
  is token *j*'s learned "direction." `h1` aligned with column *j* ⇒ large dot
  product ⇒ high logit for token *j*.
- **"Linear map"** = matrix multiply (+ maybe a bias). No activation, no
  nonlinearity. A pure projection 768-dim → 50257-dim.
- (distilgpt2: `W` is the input embedding table reused — "weight tying" — so a
  logit measures alignment of the hidden state with each token's embedding.)

**What a logit is:** a raw, unbounded score. Can be negative. Doesn't sum to 1.
Not a probability. Higher = model prefers that token as the continuation.
Example: `logits = [1.2, 0.5, 3.1, 0.2, -0.8]` → `"sat"` (3.1) leads.

**Why N logit-vectors for an N-token input:**
```
ids [0, 1]  ("the", "cat")
      │
      ▼   transformer layers (ALL positions in parallel)
   h0 (768)          h1 (768)
      │                 │
      ▼  lm_head        ▼  lm_head      (same 768×50257 matrix every position)
logits[0] (50257)   logits[1] (50257)
"what follows       "what follows
 'the'"              'the cat'"   ← the only row generation uses
```
- Transformers process every position in parallel (one forward pass).
- Each position predicts the token that comes **after it**.
- During generation you already know all earlier tokens, so you read only
  `logits[-1]` and ignore the rest.
- **The waste:** to generate token 3 you feed `[the, cat, sat]`; the model
  recomputes `h0, h1, h2` but only uses `h2`. `h0, h1` repeat last step's work.
  **KV cache** (Step 9) stores the reusable internals for positions `0..t-1` so
  step *t* only computes the one new token.

### 3. Picking the next token

**argmax (greedy)**
- `argmax` = index of the largest value. `argmax([1.2,0.5,3.1,0.2,-0.8]) = 2` →
  `"sat"`.
- Greedy decoding = take argmax every step.
- **Deterministic**: same input → same output, always. (`do_sample=False`.)

**softmax — logits → probability distribution** (needed for sampling)
- Formula: `softmax(x)_i = e^(x_i) / Σ_j e^(x_j)`
- Steps: exponentiate each logit (→ all positive, gaps amplified), divide by the
  sum (→ values sum to 1).
- Why `e^x`: forces positivity, makes larger logits dominate smoothly.
- Worked (toy logits above):

  | token | logit | e^logit | prob |
  |-------|-------|---------|------|
  | the   | 1.2   | 3.32    | 0.115 |
  | cat   | 0.5   | 1.65    | 0.057 |
  | sat   | 3.1   | 22.20   | 0.770 |
  | dog   | 0.2   | 1.22    | 0.042 |
  | <eos> | -0.8  | 0.45    | 0.016 |
  |       |       | Σ≈28.84 | Σ=1.000 |

**sampling**
- Draw from the softmax distribution (weighted die) instead of taking the max.
- Non-deterministic → more diverse output, sometimes incoherent.

**temperature** (request param, added Step 3)
- Divide logits by `T` before softmax.
- `T < 1` → gaps widen → sharper → more greedy-like.
- `T > 1` → gaps shrink → flatter → more random.
- `T → 0` → argmax. `T = 1` → unchanged.

### 4. Autoregressive loop
```
[the,cat] → sat → [the,cat,sat] → dog → [the,cat,sat,dog] → <eos> → stop
```
- Model returns **one** token; append it and run again on the longer sequence.
- **Autoregressive** = each token conditioned on all previous tokens, *including
  ones the model just generated*.

### 5. Stopping (whichever comes first)
- Generated `max_new_tokens` new tokens (caller's cap), OR
- Model picked the **EOS** token = learned "output complete" signal.
- `skip_special_tokens=True` in `decode` drops EOS etc. from the returned string.

### 6. Detokenize
- New ids → text, via the tokenizer.

### 7. Where each concept recurs in this project
- **Step 2**: call `model.generate()` — it runs the whole loop (argmax, stop
  conditions) for you.
- **Step 3**: expose `temperature`, `max_new_tokens` as validated params.
- **Step 6**: hand-write the loop with `yield` so tokens stream one at a time.
- **Step 9**: add KV cache so step *t* doesn't recompute steps `1..t-1`.

### 8. Interview one-liners (say these cold)
- **Logits**: raw unnormalized scores over the vocabulary from the model's final
  linear layer; one per token.
- **Softmax**: turns logits into a probability distribution via `e^x / Σ e^x`.
- **argmax / greedy**: pick the highest-scoring token each step; deterministic.
- **Sampling**: draw from the softmax distribution; temperature reshapes it
  before the draw.
- **Autoregressive decoding**: generate one token, append, repeat; each token
  conditioned on all prior tokens.
- **KV cache**: reuse past tokens' attention keys/values so each step is O(1) new
  work instead of O(sequence length).
