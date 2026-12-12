"""
Static configuration for the inference service.

Everything here is a constant chosen once. No logic, no environment parsing (add
that only if the project actually needs it later). One module means model choice,
limits, and device live in exactly one place — swapping distilgpt2 for a bigger
model at Step 13 is a one-line edit here.
"""

from __future__ import annotations

# --- model -------------------------------------------------------------------
# distilgpt2: 82M params, public (no HF token), CPU-fast. See INFERENCE_PROJECT_PLAN.md.
MODEL_NAME: str = "distilgpt2"

# --- device ----------------------------------------------------------------
# None => auto-detect inside TextGenerator ("cuda" if available else "cpu").
# Force a specific device by setting "cpu" or "cuda" here.
DEVICE: str | None = None

# --- request limits (enforced in Step 3, defined here now) ------------------
# distilgpt2's total context window is 1024 tokens. MAX_INPUT_TOKENS is the
# prompt cap in TOKENS (not characters); leave headroom for generated tokens.
MAX_INPUT_TOKENS: int = 512

# Hard ceiling on new tokens per request regardless of what the caller asks for
# — protects tail latency and memory.
MAX_NEW_TOKENS_CEILING: int = 256

# Used when the caller omits max_new_tokens.
DEFAULT_MAX_NEW_TOKENS: int = 64
