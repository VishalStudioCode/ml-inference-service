"""
Spec for app.model.TextGenerator. These start RED. Make them green by
implementing load() and generate().

Do not edit a test to fit a broken implementation. If you think a test is wrong,
say so and we discuss it — reading these tests is part of the lesson.
"""

from __future__ import annotations

import pytest


def test_load_populates_model_and_tokenizer(generator):
    assert generator.model is not None
    assert generator.tokenizer is not None


def test_generate_returns_nonempty_string(generator):
    out = generator.generate(prompt="The quick brown fox", max_new_tokens=10)
    assert isinstance(out, str)
    assert len(out) > 0


def test_generate_is_deterministic(generator):
    a = generator.generate(prompt="Hello world", max_new_tokens=15)
    b = generator.generate(prompt="Hello world", max_new_tokens=15)
    assert a == b, "greedy decoding must be deterministic across calls"


def test_generate_continues_the_prompt(generator):
    prompt = "The capital of France is"
    out = generator.generate(prompt=prompt, max_new_tokens=5)
    assert out.startswith(prompt), (
        "HF generate() returns prompt + continuation. If you deliberately strip "
        "the prompt from the return value, change this test on purpose and note why."
    )


def test_generate_respects_max_new_tokens(generator):
    """
    Asking for more new tokens should yield a longer string than asking for few.
    Exact token counting is fiddly (a Step 3/9 concern); a length inequality is
    enough to prove max_new_tokens is actually wired through to generate().
    """
    short = generator.generate(prompt="Once upon a time", max_new_tokens=3)
    long = generator.generate(prompt="Once upon a time", max_new_tokens=40)
    assert len(long) > len(short)


def test_generate_before_load_raises():
    from app.model import TextGenerator

    fresh = TextGenerator()
    with pytest.raises(RuntimeError):
        fresh.generate(prompt="x", max_new_tokens=5)
