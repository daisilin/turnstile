import openai

import turnstile

from conftest import MODEL


def test_streaming_response(oai: openai.OpenAI) -> None:
    stream = oai.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        max_tokens=32,
        stream=True,
    )

    chunks = list(stream)
    assert len(chunks) >= 3, (
        f"should have at least 3 chunks (role + content + finish), got {len(chunks)}"
    )

    assert chunks[0].choices[0].delta.role == "assistant"

    content_pieces = [
        c.choices[0].delta.content
        for c in chunks
        if c.choices[0].delta.content
    ]
    assert len(content_pieces) > 0, "should have at least one content chunk"

    full_text = "".join(content_pieces)
    assert full_text, "concatenated content should not be empty"

    assert chunks[-1].choices[0].finish_reason == "stop"

    ids = {c.id for c in chunks}
    assert len(ids) == 1, "all chunks should share the same id"
    assert ids.pop().startswith("turnstile-")


def test_streaming_records_training_data(
    proxy: turnstile.Proxy, oai: openai.OpenAI, group_id: str
) -> None:
    stream = oai.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=8,
        stream=True,
    )
    for _ in stream:
        pass

    sequences = proxy.get_training_sequences(group_id)
    assert len(sequences) > 0, "streaming request should produce training sequences"

    seq = sequences[0]
    assert len(seq.tokens) > 0
    assert len(seq.mask) == len(seq.tokens)
    assert len(seq.logprobs) == len(seq.tokens)

    input_count = sum(1 for m in seq.mask if not m)
    output_count = sum(1 for m in seq.mask if m)
    assert input_count > 0, "should have input tokens"
    assert output_count > 0, "should have output tokens"
