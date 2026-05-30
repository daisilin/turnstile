"""Verify fixture output tokens parse to the same chat response as sglang.

The fixtures store the mocked sglang `/generate` token output. This test decodes
those output tokens, passes the text through sglang's real chat response parser,
and compares that normalized chat response to Turnstile's fixture response.
"""

import copy
import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import FIXTURES_DIR, MODEL_CONFIGS, alias_for_model, get_processor
from sglang_import_shim import SglangChatApi, load_sglang_chat_api


@dataclass(frozen=True)
class ResponseMismatch:
    reason: str
    sglang_response: dict[str, Any]
    turnstile_response: dict[str, Any]


def _response(value: str) -> dict[str, Any]:
    return json.loads(value)


RESPONSE_MISMATCH_BLACKLIST: dict[tuple[str, str], ResponseMismatch] = {
    (
        'malformed_tool_call_backslash_single_quote',
        'request_1',
    ): ResponseMismatch(
        reason='sglang skips malformed tool_call JSON; turnstile emits parse_failure',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"python -c \\'import os; print(os.getcwd())\\'\"}}\n</tool_call>",
                    "role": "assistant"
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-malformed_tool_call_backslash_single_quote-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 29,
                "prompt_tokens": 181,
                "total_tokens": 210
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"python -c \\'import os; print(os.getcwd())\\'\"}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"name\": \"bash\", \"arguments\": {\"command\": \"python -c \\'import os; print(os.getcwd())\\'\"}}",
                          "name": "parse_failure"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-malformed_tool_call_backslash_single_quote-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 29,
                "prompt_tokens": 181,
                "total_tokens": 210
              }
            }
            '''
        ),
    ),
    (
        'malformed_tool_call_control_char',
        'request_1',
    ): ResponseMismatch(
        reason='sglang skips malformed tool_call JSON; turnstile emits parse_failure',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"sed -i '/class Plane/ a\\\\\n    def find_all(self):' utils.py\"}}\n</tool_call>",
                    "role": "assistant"
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-malformed_tool_call_control_char-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 36,
                "prompt_tokens": 181,
                "total_tokens": 217
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"sed -i '/class Plane/ a\\\\\n    def find_all(self):' utils.py\"}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"name\": \"bash\", \"arguments\": {\"command\": \"sed -i '/class Plane/ a\\\\\n    def find_all(self):' utils.py\"}}",
                          "name": "parse_failure"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-malformed_tool_call_control_char-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 36,
                "prompt_tokens": 181,
                "total_tokens": 217
              }
            }
            '''
        ),
    ),
    (
        'malformed_tool_call_invalid_escape',
        'request_1',
    ): ResponseMismatch(
        reason='sglang skips malformed tool_call JSON; turnstile emits parse_failure',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"sed -i 's/^    return paragraph/c\\        paragraph = self._add_paragraph()\\n        return paragraph' file.py\"}}\n</tool_call>",
                    "role": "assistant"
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-malformed_tool_call_invalid_escape-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 43,
                "prompt_tokens": 181,
                "total_tokens": 224
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"sed -i 's/^    return paragraph/c\\        paragraph = self._add_paragraph()\\n        return paragraph' file.py\"}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"name\": \"bash\", \"arguments\": {\"command\": \"sed -i 's/^    return paragraph/c\\        paragraph = self._add_paragraph()\\n        return paragraph' file.py\"}}",
                          "name": "parse_failure"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-malformed_tool_call_invalid_escape-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 43,
                "prompt_tokens": 181,
                "total_tokens": 224
              }
            }
            '''
        ),
    ),
    (
        'malformed_tool_call_invalid_escape_followup',
        'request_1',
    ): ResponseMismatch(
        reason='sglang skips malformed tool_call JSON; turnstile emits parse_failure',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"sed -i 's/^    return paragraph/c\\        paragraph = self._add_paragraph()\\n        return paragraph' file.py\"}}\n</tool_call>",
                    "role": "assistant"
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-malformed_tool_call_invalid_escape_followup-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 43,
                "prompt_tokens": 181,
                "total_tokens": 224
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"sed -i 's/^    return paragraph/c\\        paragraph = self._add_paragraph()\\n        return paragraph' file.py\"}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"name\": \"bash\", \"arguments\": {\"command\": \"sed -i 's/^    return paragraph/c\\        paragraph = self._add_paragraph()\\n        return paragraph' file.py\"}}",
                          "name": "parse_failure"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-malformed_tool_call_invalid_escape_followup-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 43,
                "prompt_tokens": 181,
                "total_tokens": 224
              }
            }
            '''
        ),
    ),
    (
        'malformed_tool_call_single_quotes',
        'request_1',
    ): ResponseMismatch(
        reason='sglang skips malformed tool_call JSON; turnstile emits parse_failure',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": 'echo hello world'}}\n</tool_call>",
                    "role": "assistant"
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-malformed_tool_call_single_quotes-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 20,
                "prompt_tokens": 181,
                "total_tokens": 201
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": 'echo hello world'}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"name\": \"bash\", \"arguments\": {\"command\": 'echo hello world'}}",
                          "name": "parse_failure"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-malformed_tool_call_single_quotes-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 20,
                "prompt_tokens": 181,
                "total_tokens": 201
              }
            }
            '''
        ),
    ),
    (
        'malformed_tool_call_unescaped_quotes',
        'request_1',
    ): ResponseMismatch(
        reason='sglang skips malformed tool_call JSON; turnstile emits parse_failure',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"find . -name \\\"test.py\\\" -exec sed -i 's/^    \\\"\\\"\\\"Return.*/    \"\"\"Return/' {} \\\\;\"}}\n</tool_call>",
                    "role": "assistant"
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-malformed_tool_call_unescaped_quotes-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 47,
                "prompt_tokens": 181,
                "total_tokens": 228
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"find . -name \\\"test.py\\\" -exec sed -i 's/^    \\\"\\\"\\\"Return.*/    \"\"\"Return/' {} \\\\;\"}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"name\": \"bash\", \"arguments\": {\"command\": \"find . -name \\\"test.py\\\" -exec sed -i 's/^    \\\"\\\"\\\"Return.*/    \"\"\"Return/' {} \\\\;\"}}",
                          "name": "parse_failure"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-malformed_tool_call_unescaped_quotes-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 47,
                "prompt_tokens": 181,
                "total_tokens": 228
              }
            }
            '''
        ),
    ),
    (
        'malformed_tool_call_invalid_escape_followup',
        'request_2',
    ): ResponseMismatch(
        reason='sglang removes parsed tool_call block from assistant content',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"command\":\"ls\"}",
                          "name": "bash"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-malformed_tool_call_invalid_escape_followup-2",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 19,
                "prompt_tokens": 240,
                "total_tokens": 259
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"command\":\"ls\"}",
                          "name": "bash"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-malformed_tool_call_invalid_escape_followup-2",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 19,
                "prompt_tokens": 240,
                "total_tokens": 259
              }
            }
            '''
        ),
    ),
    (
        'qwen3_empty_thinking_tool_call',
        'request_1',
    ): ResponseMismatch(
        reason='sglang removes parsed tool_call block from assistant content',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\n</think>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"a\":1,\"b\":2}",
                          "name": "add"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-qwen3_empty_thinking_tool_call-1",
              "model": "Qwen/Qwen3-0.6B",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 29,
                "prompt_tokens": 166,
                "total_tokens": 195
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\n</think>\n\n<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"a\":1,\"b\":2}",
                          "name": "add"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-qwen3_empty_thinking_tool_call-1",
              "model": "Qwen/Qwen3-0.6B",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 29,
                "prompt_tokens": 166,
                "total_tokens": 195
              }
            }
            '''
        ),
    ),
    (
        'qwen3_empty_thinking_tool_call_qwen2_5_0_5b_instruct',
        'request_1',
    ): ResponseMismatch(
        reason='sglang removes parsed tool_call block from assistant content',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\n</think>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"a\":1,\"b\":2}",
                          "name": "add"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-qwen3_empty_thinking_tool_call_qwen2_5_0_5b_instruct-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 31,
                "prompt_tokens": 182,
                "total_tokens": 213
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\n</think>\n<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"a\":1,\"b\":2}",
                          "name": "add"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-qwen3_empty_thinking_tool_call_qwen2_5_0_5b_instruct-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 31,
                "prompt_tokens": 182,
                "total_tokens": 213
              }
            }
            '''
        ),
    ),
    (
        'qwen3_tool_call_thinking',
        'request_1',
    ): ResponseMismatch(
        reason='sglang removes parsed tool_call block from assistant content',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\nOkay, the user just asked about the weather in NYC after previously asking about SF. I need to check if there's a function available for that. The tools provided include the get_weather function, which requires a location parameter. Since the user is now asking about New York City, I should call the same function again with \"New York City\" as the location. I'll make sure to format the tool call correctly in JSON within the specified XML tags.\n</think>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"location\":\"New York City\"}",
                          "name": "get_weather"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-qwen3_tool_call_thinking-1",
              "model": "Qwen/Qwen3-0.6B",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 117,
                "prompt_tokens": 229,
                "total_tokens": 346
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\nOkay, the user just asked about the weather in NYC after previously asking about SF. I need to check if there's a function available for that. The tools provided include the get_weather function, which requires a location parameter. Since the user is now asking about New York City, I should call the same function again with \"New York City\" as the location. I'll make sure to format the tool call correctly in JSON within the specified XML tags.\n</think>\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"New York City\"}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"location\":\"New York City\"}",
                          "name": "get_weather"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-qwen3_tool_call_thinking-1",
              "model": "Qwen/Qwen3-0.6B",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 117,
                "prompt_tokens": 229,
                "total_tokens": 346
              }
            }
            '''
        ),
    ),
    (
        'tool_call_content_and_tool_calls_duplication',
        'request_1',
    ): ResponseMismatch(
        reason='sglang removes parsed tool_call block from assistant content',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\nI need to find all Python test files in the project directory.\n</think>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"command\":\"find /workspace -name test_*.py -type f\"}",
                          "name": "bash"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-tool_call_content_and_tool_calls_duplication-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 49,
                "prompt_tokens": 181,
                "total_tokens": 230
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\nI need to find all Python test files in the project directory.\n</think>\n\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"find /workspace -name test_*.py -type f\"}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"command\":\"find /workspace -name test_*.py -type f\"}",
                          "name": "bash"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-tool_call_content_and_tool_calls_duplication-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 49,
                "prompt_tokens": 181,
                "total_tokens": 230
              }
            }
            '''
        ),
    ),
    (
        'tool_call_content_and_tool_calls_duplication',
        'request_2',
    ): ResponseMismatch(
        reason='sglang removes parsed tool_call block from assistant content',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\nI will run the parser test file.\n</think>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"command\":\"cd /workspace && python -m pytest tests/test_parser.py -v\"}",
                          "name": "bash"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-tool_call_content_and_tool_calls_duplication-2",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 46,
                "prompt_tokens": 299,
                "total_tokens": 345
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\nI will run the parser test file.\n</think>\n\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"cd /workspace && python -m pytest tests/test_parser.py -v\"}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"command\":\"cd /workspace && python -m pytest tests/test_parser.py -v\"}",
                          "name": "bash"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-tool_call_content_and_tool_calls_duplication-2",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 46,
                "prompt_tokens": 269,
                "total_tokens": 315
              }
            }
            '''
        ),
    ),
    (
        'tool_call_inside_think_block',
        'request_1',
    ): ResponseMismatch(
        reason='sglang removes parsed tool_call block from assistant content',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\nLet me think about this. I should use the get_weather tool.",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"location\":\"Paris\"}",
                          "name": "get_weather"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      },
                      {
                        "function": {
                          "arguments": "{\"location\":\"Paris\"}",
                          "name": "get_weather"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-tool_call_inside_think_block-1",
              "model": "Qwen/Qwen3-0.6B",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 64,
                "prompt_tokens": 172,
                "total_tokens": 236
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\nLet me think about this. I should use the get_weather tool.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}}\n</tool_call>\nYes, that looks right.\n</think>\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"location\":\"Paris\"}",
                          "name": "get_weather"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-tool_call_inside_think_block-1",
              "model": "Qwen/Qwen3-0.6B",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 64,
                "prompt_tokens": 172,
                "total_tokens": 236
              }
            }
            '''
        ),
    ),
    (
        'tool_call_thinking',
        'request_1',
    ): ResponseMismatch(
        reason='sglang removes parsed tool_call block from assistant content',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\nThe C++ code works standalone so the problem is in Python packaging. The setup.py probably needs an Extension definition to compile the C++ into a shared library. Let me check and fix it.\n</think>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"command\":\"cd /home/user/stringtools && python setup.py build && python setup.py install\"}",
                          "name": "bash"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-tool_call_thinking-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 79,
                "prompt_tokens": 344,
                "total_tokens": 423
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\nThe C++ code works standalone so the problem is in Python packaging. The setup.py probably needs an Extension definition to compile the C++ into a shared library. Let me check and fix it.\n</think>\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"cd /home/user/stringtools && python setup.py build && python setup.py install\"}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"command\":\"cd /home/user/stringtools && python setup.py build && python setup.py install\"}",
                          "name": "bash"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-tool_call_thinking-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 79,
                "prompt_tokens": 344,
                "total_tokens": 423
              }
            }
            '''
        ),
    ),
    (
        'tool_schema_key_order',
        'request_1',
    ): ResponseMismatch(
        reason='sglang removes parsed tool_call block from assistant content',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"a\":1,\"b\":2}",
                          "name": "add"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-tool_schema_key_order-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 25,
                "prompt_tokens": 182,
                "total_tokens": 207
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"a\":1,\"b\":2}",
                          "name": "add"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-tool_schema_key_order-1",
              "model": "Qwen/Qwen2.5-0.5B-Instruct",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 25,
                "prompt_tokens": 182,
                "total_tokens": 207
              }
            }
            '''
        ),
    ),
    (
        'tool_schema_key_order_qwen3_0_6b',
        'request_1',
    ): ResponseMismatch(
        reason='sglang removes parsed tool_call block from assistant content',
        sglang_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\nOkay, the user wants to add 1 and 2. Let me check the available tools. There's a function called add that takes two numbers, a and b. The parameters are required, so I need to make sure to include both. The numbers are 1 and 2, so I'll call the add function with those values. No other functions are needed here. Just a simple addition.\n</think>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"a\":1,\"b\":2}",
                          "name": "add"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-tool_schema_key_order_qwen3_0_6b-1",
              "model": "Qwen/Qwen3-0.6B",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 111,
                "prompt_tokens": 166,
                "total_tokens": 277
              }
            }
            '''
        ),
        turnstile_response=_response(
            r'''
            {
              "choices": [
                {
                  "finish_reason": "tool_calls",
                  "index": 0,
                  "message": {
                    "content": "<think>\nOkay, the user wants to add 1 and 2. Let me check the available tools. There's a function called add that takes two numbers, a and b. The parameters are required, so I need to make sure to include both. The numbers are 1 and 2, so I'll call the add function with those values. No other functions are needed here. Just a simple addition.\n</think>\n\n<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}\n</tool_call>",
                    "role": "assistant",
                    "tool_calls": [
                      {
                        "function": {
                          "arguments": "{\"a\":1,\"b\":2}",
                          "name": "add"
                        },
                        "id": "<tool-call-id>",
                        "type": "function"
                      }
                    ]
                  }
                }
              ],
              "created": 1700000000,
              "id": "turnstile-fixture-tool_schema_key_order_qwen3_0_6b-1",
              "model": "Qwen/Qwen3-0.6B",
              "object": "chat.completion",
              "usage": {
                "completion_tokens": 111,
                "prompt_tokens": 166,
                "total_tokens": 277
              }
            }
            '''
        ),
    ),
}


def _new_sglang_serving_for_responses(sglang: SglangChatApi) -> Any:
    serving = sglang.OpenAIServingChat.__new__(sglang.OpenAIServingChat)
    serving.tokenizer_manager = SimpleNamespace(
        server_args=SimpleNamespace(enable_cache_report=False),
    )
    serving.template_manager = SimpleNamespace(force_reasoning=False)
    serving.tool_call_parser = "qwen"
    serving.reasoning_parser = None
    return serving


def _sglang_text_from_output_tokens(fixture: dict[str, Any]) -> str:
    request = fixture["request"]
    alias = alias_for_model(request["model"])
    processor = get_processor(MODEL_CONFIGS[alias])
    return processor.decode(
        fixture["sglang_response"]["output_ids"],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def _chat_response_from_sglang(case_name: str, request_name: str) -> dict[str, Any]:
    fixture = _load_fixture(case_name, request_name)
    sglang = load_sglang_chat_api()
    chat_request = sglang.ChatCompletionRequest(**fixture["request"])
    sglang_response = copy.deepcopy(fixture["sglang_response"])
    sglang_response["text"] = _sglang_text_from_output_tokens(fixture)
    sglang_response["meta_info"]["id"] = fixture["response"]["id"]

    serving = _new_sglang_serving_for_responses(sglang)
    response = serving._build_chat_response(
        chat_request,
        [sglang_response],
        fixture["response"]["created"],
    )
    return response.model_dump(mode="json", exclude_none=True)


def _load_fixture(case_name: str, request_name: str) -> dict[str, Any]:
    case_dir = FIXTURES_DIR / case_name
    return json.loads((case_dir / f"{request_name}.json").read_text())


def _normalize_response(response: dict[str, Any]) -> dict[str, Any]:
    """Remove fields that are incidental to response parsing parity."""
    normalized = copy.deepcopy(response)
    normalized.pop("metadata", None)
    normalized.pop("sglext", None)

    usage = normalized.get("usage") or {}
    usage.pop("prompt_tokens_details", None)
    if usage.get("reasoning_tokens") == 0:
        usage.pop("reasoning_tokens", None)

    for choice in normalized.get("choices", []):
        choice.pop("logprobs", None)
        choice.pop("matched_stop", None)
        message = choice.get("message") or {}
        message.pop("reasoning_content", None)
        tool_calls = message.get("tool_calls")
        if not tool_calls:
            message.pop("tool_calls", None)
            continue

        for tool_call in tool_calls:
            tool_call["id"] = "<tool-call-id>"
            tool_call.pop("index", None)
            function = tool_call.get("function") or {}
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    function["arguments"] = json.dumps(
                        json.loads(arguments),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                except json.JSONDecodeError:
                    pass

    return normalized


def _fixture_responses(case_name: str, request_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    fixture = _load_fixture(case_name, request_name)
    sglang_response = _normalize_response(
        _chat_response_from_sglang(case_name, request_name)
    )
    turnstile_response = _normalize_response(fixture["response"])
    return sglang_response, turnstile_response


def _pretty(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


def test_response_matches_sglang(case_name: str, request_name: str) -> None:
    if mismatch := RESPONSE_MISMATCH_BLACKLIST.get((case_name, request_name)):
        pytest.skip(mismatch.reason)

    sglang_response, turnstile_response = _fixture_responses(case_name, request_name)
    assert sglang_response == turnstile_response, (
        f"Response mismatch for {case_name}/{request_name}\n"
        f"sglang:\n{_pretty(sglang_response)}\n"
        f"turnstile:\n{_pretty(turnstile_response)}"
    )


def test_blacklisted_response_mismatches_are_current() -> None:
    for (case_name, request_name), mismatch in RESPONSE_MISMATCH_BLACKLIST.items():
        sglang_response, turnstile_response = _fixture_responses(case_name, request_name)
        assert sglang_response == mismatch.sglang_response, (
            f"Blacklisted sglang response changed for {case_name}/{request_name}.\n"
            f"pinned sglang:\n{_pretty(mismatch.sglang_response)}\n"
            f"live sglang:\n{_pretty(sglang_response)}"
        )
        assert turnstile_response == mismatch.turnstile_response, (
            f"Blacklisted turnstile response changed for {case_name}/{request_name}.\n"
            f"pinned turnstile:\n{_pretty(mismatch.turnstile_response)}\n"
            f"live turnstile:\n{_pretty(turnstile_response)}"
        )
        assert mismatch.sglang_response != mismatch.turnstile_response, (
            f"Blacklisted response {case_name}/{request_name} now matches. "
            "Remove it from RESPONSE_MISMATCH_BLACKLIST."
        )
