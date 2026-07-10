from __future__ import annotations

from turnstile.client import TurnstileClient
from turnstile.types import CreateGroupResponse, TrainingSequence, TrainingSequencesResponse

__all__ = [
    "CreateGroupResponse",
    "TurnstileClient",
    "TrainingSequence",
    "TrainingSequencesResponse",
]

# Framework adapters live under ``turnstile.adapters`` (e.g.
# ``turnstile.adapters.slime``) and are imported explicitly by callers, so the
# base client import never pulls in trainer-specific conversion code.
