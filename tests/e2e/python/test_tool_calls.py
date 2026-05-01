import openai

import turnstile

from conftest import MODEL


def test_tool_call_conversation(
    proxy: turnstile.Proxy, oai: openai.OpenAI, group_id: str
) -> None:
    resp = oai.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": "What's the weather in San Francisco?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call_weather_1",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location":"San Francisco"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_weather_1",
                "content": '{"temperature": 72, "condition": "sunny"}',
            },
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["location"],
                    },
                },
            }
        ],
        max_tokens=32,
    )

    assert resp.choices[0].message.content

    sequences = proxy.get_training_sequences(group_id)
    assert len(sequences) > 0, "should have at least one training sequence"

    seq = sequences[0]
    assert len(seq.mask) == len(seq.tokens)
    assert len(seq.tokens) > 0

    output_count = sum(1 for m in seq.mask if m)
    assert output_count > 0, "should have output tokens"


def test_parallel_tool_calls(oai: openai.OpenAI) -> None:
    resp = oai.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": "Weather in SF and NYC?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call_1",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location":"San Francisco"}',
                        },
                    },
                    {
                        "type": "function",
                        "id": "call_2",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location":"New York"}',
                        },
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "72F sunny",
            },
            {
                "role": "tool",
                "tool_call_id": "call_2",
                "content": "65F cloudy",
            },
        ],
        max_tokens=32,
    )

    assert resp.choices[0].message.content
