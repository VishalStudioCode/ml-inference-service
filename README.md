# ML Inference Server API

An LLM text generation inference server built from scratch to study serving internals:
 - request lifecycle
 - dynamic batching
 - KV-cache reuse
 - continuous batching

## Stack
 - model = distilgpt2 via HuggingFace transformers
 - language = Python
 - runs on CPU (Apple Silicon M1)
 - API = FastAPI
 - concurrency = asyncio

## Status

Step 1 from INFERENCE_PROJECT_PLAN.md

