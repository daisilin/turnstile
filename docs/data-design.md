# Data Design

<!--
Layout note: keep the forward representation path top-to-bottom:
OpenAI chat messages -> normalized messages -> rendered prompt text -> token ID
sequence. The reverse/parser path should stay off to the side. Mermaid layout is
sensitive to edge direction, so the tokenize edge is written from rendered
prompt text to token ID sequence to keep tokens below prompt text, while the
detokenize edge still points back from token ID sequence to rendered prompt text.

Line style note: dashed edges are chosen canonical conversions from a family of
valid definitions. Dotted edges are intentionally non-canonical: there is no one
true definition for that conversion.
-->

```mermaid
flowchart TB
    A["OpenAI chat messages"]
    B["normalized messages"]
    C["rendered prompt text"]
    D["token ID sequence"]
    E["parsed prompt events"]

    A -- "normalize / canonicalize" --> B
    B -- "render template<br/>(per model)" --> C
    D -- "detokenize" --> C
    C -- "tokenize<br/>(canonical choice)" --> D
    E <.-|"parse<br/>(no canonical choice)"| C
    A <---|"project<br/>(canonical choice)"| E

    linkStyle 3 stroke-dasharray: 6 4
    linkStyle 5 stroke-dasharray: 6 4
```

## Edge Semantics

Solid arrows are single chosen conversions in the data path. Non-solid arrows
mark conversions where more than one valid definition exists.

Dashed arrows are configurable choices where the system still selects one
canonical definition. Tokenization has model- or tokenizer-specific choices, but
for a given run the tokenizer is fixed. Projection from parsed prompt events into
OpenAI chat messages may also have policy choices, but the system should choose
one policy.

The dotted parser edge is different. Parsing rendered prompt text has no single
canonical definition. Different parser implementations may recover different
event structures from the same text.

## Intermediate Representations

The two intermediate representations are intentionally separate.

Normalized messages are the forward-path representation. They are derived from
known OpenAI chat messages and must be structured enough to render into a model
prompt.

Parsed prompt events are the recovery-path representation. They are recovered
from flat rendered text and may be ambiguous, partial, malformed,
template-specific, or lossy.

Collapsing these into one node would imply parser output has the same contract
as renderer input. That hides the main constraint: parsing a prompt can recover
evidence about structure without recovering the original structured messages.

## Round Trips

For a fixed tokenizer, `rendered prompt text -> token ID sequence -> rendered
prompt text` should be the identity. The reverse, `token ID sequence -> rendered
prompt text -> token ID sequence`, is not guaranteed to be the identity:
multiple token ID sequences may decode to the same text, and tokenization may
choose a canonical segmentation.

## Prompt Recovery

Parsing and projection are not a round trip. The path from rendered prompt text
through parsed prompt events to OpenAI chat messages is best-effort recovery. A
rendered prompt may lose or normalize message-level structure, and a parser may
be partial, configurable, or implementation-specific. The chosen projection into
OpenAI chat messages may also make choices about roles, tool calls, reasoning
content, malformed structures, and template-only markers.
