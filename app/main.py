"""
FastAPI application — the HTTP layer for the inference server.

WRITE THIS FILE FROM SCRATCH.

Contract to satisfy: tests/test_api.py
Responsibilities (yours to structure):
  - create the FastAPI app
  - load ONE TextGenerator (app.model.TextGenerator) before any request, reuse it
  - POST /generate : JSON {"prompt": str, "max_new_tokens": int?} -> {"text": str}

Constraints:
  - no torch / transformers imports in this file (that lives in app/model.py)
  - request/response validation stays minimal for Step 2; Step 3 hardens it

Talk through your approach with the guide before writing (how the model gets
loaded once and stays reachable from the handler; what the handler does per
request), then implement.
"""

import fastapi # python api library

