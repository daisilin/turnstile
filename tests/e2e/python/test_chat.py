import uuid

import openai

import turnstile

from conftest import MODEL


def test_chat_completion(proxy: turnstile.Proxy, oai: openai.OpenAI, group_id: str) -> None:
    resp = oai.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        max_tokens=32,
    )

    assert resp.choices[0].message.content
    assert resp.id.startswith("turnstile-")
    assert resp.created > 1_700_000_000

    sequences = proxy.get_training_sequences(group_id)
    assert len(sequences) == 1

    seq = sequences[0]
    assert len(seq.tokens) > 0
    assert len(seq.mask) == len(seq.tokens)
    assert len(seq.logprobs) == len(seq.tokens)

    first_true = seq.mask.index(True)
    assert first_true > 0, "should have input tokens"
    assert first_true < len(seq.mask), "should have output tokens"

    for i, m in enumerate(seq.mask):
        if i < first_true:
            assert m is False, f"mask[{i}] should be False (input)"
        else:
            assert m is True, f"mask[{i}] should be True (output)"

    for i, lp in enumerate(seq.logprobs):
        if i < first_true:
            assert lp == 0.0, f"input logprob[{i}] should be 0.0, got {lp}"
        else:
            assert lp <= 0.0, f"output logprob[{i}] should be <= 0.0, got {lp}"


def test_group_isolation(proxy: turnstile.Proxy, oai: openai.OpenAI, group_id: str) -> None:
    oai.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=8,
    )

    unused_group = f"pytest-unused-{uuid.uuid4().hex[:12]}"
    assert proxy.get_training_sequences(unused_group) == []


def test_clear_group(proxy: turnstile.Proxy, oai: openai.OpenAI, group_id: str) -> None:
    oai.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=8,
    )

    assert len(proxy.get_training_sequences(group_id)) > 0

    proxy.clear_group(group_id)

    assert proxy.get_training_sequences(group_id) == []
