import openai

import turnstile

from conftest import MODEL


def test_multi_turn_merges(proxy: turnstile.Proxy, group_id: str) -> None:
    client = openai.OpenAI(
        base_url=f"http://{proxy.addr}/group/{group_id}/v1",
        api_key="unused",
    )

    turn1 = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a concise math assistant."},
            {"role": "user", "content": "What is 2 + 2? Answer with only the number."},
        ],
        max_tokens=32,
        temperature=0.0,
    )
    assistant_text = turn1.choices[0].message.content

    client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a concise math assistant."},
            {"role": "user", "content": "What is 2 + 2? Answer with only the number."},
            {"role": "assistant", "content": assistant_text},
            {"role": "user", "content": "What is 3 + 3? Answer with only the number."},
        ],
        max_tokens=32,
        temperature=0.0,
    )

    sequences = proxy.get_training_sequences(group_id)
    assert len(sequences) == 1, (
        f"two continuation turns should merge into one sequence, got {len(sequences)}"
    )

    seq = sequences[0]
    mask = seq.mask
    assert len(mask) == len(seq.tokens)
    assert len(seq.logprobs) == len(seq.tokens)

    first_true = mask.index(True)
    false_after_first_output = None
    for i in range(first_true, len(mask)):
        if not mask[i]:
            false_after_first_output = i
            break
    assert false_after_first_output is not None, (
        "mask should have a false region (user turn) between two output regions"
    )

    second_true = None
    for i in range(false_after_first_output, len(mask)):
        if mask[i]:
            second_true = i
            break
    assert second_true is not None, (
        "mask should have a second output region after the gap"
    )


def test_interleaved_conversations(proxy: turnstile.Proxy, group_id: str) -> None:
    client = openai.OpenAI(
        base_url=f"http://{proxy.addr}/group/{group_id}/v1",
        api_key="unused",
    )

    a1 = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        max_tokens=32,
        temperature=0.0,
    )
    a1_text = a1.choices[0].message.content

    b1 = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a math tutor."},
            {"role": "user", "content": "What is 7 times 8?"},
        ],
        max_tokens=32,
        temperature=0.0,
    )
    b1_text = b1.choices[0].message.content

    client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": a1_text},
            {"role": "user", "content": "And what about Germany?"},
        ],
        max_tokens=32,
        temperature=0.0,
    )

    client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a math tutor."},
            {"role": "user", "content": "What is 7 times 8?"},
            {"role": "assistant", "content": b1_text},
            {"role": "user", "content": "And 9 times 6?"},
        ],
        max_tokens=32,
        temperature=0.0,
    )

    sequences = proxy.get_training_sequences(group_id)
    assert len(sequences) == 2, (
        f"two interleaved conversations should produce 2 sequences, got {len(sequences)}"
    )

    for i, seq in enumerate(sequences):
        mask = seq.mask
        assert len(mask) == len(seq.tokens)
        assert len(seq.logprobs) == len(seq.tokens)

        first_true = mask.index(True)
        false_after = None
        for j in range(first_true, len(mask)):
            if not mask[j]:
                false_after = j
                break
        assert false_after is not None, (
            f"sequence {i} should have a gap between output regions"
        )

        second_true = None
        for j in range(false_after, len(mask)):
            if mask[j]:
                second_true = j
                break
        assert second_true is not None, (
            f"sequence {i} should have a second output region"
        )
