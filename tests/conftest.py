"""
Shared pytest fixtures.

The model load is slow (~1-3s) and pure overhead to repeat, so the loaded
TextGenerator is session-scoped: built once for the whole test run.
"""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def generator():
    """A loaded TextGenerator, shared across the test session."""
    from app.model import TextGenerator

    gen = TextGenerator()
    gen.load()
    return gen


@pytest.fixture()
def client():
    """
    A FastAPI TestClient with the app's lifespan executed (so the model loads).
    Entering the `with` block is what triggers startup; leaving it triggers
    shutdown.
    """
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c
