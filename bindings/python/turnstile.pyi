from __future__ import annotations

class TrainingSequence:
    """A contiguous training sequence spanning one or more conversation turns."""

    @property
    def tokens(self) -> list[int]:
        """Token IDs for the full sequence (input + output tokens)."""
        ...

    @property
    def logprobs(self) -> list[float]:
        """Per-token log-probabilities (0.0 for input tokens)."""
        ...

    @property
    def segment_info(self) -> list[tuple[bool, int]]:
        """Run-length encoded token segments as ``(is_output, length)`` pairs."""
        ...

    @property
    def weight_versions(self) -> list[tuple[int, str]]:
        """Token offsets where the backing SGLang weight version changes."""
        ...

    @property
    def routed_experts(self) -> str | None:
        """Base64-encoded SGLang MoE routing payload, when R3 capture is enabled."""
        ...

class Proxy:
    """An embedded turnstile proxy that captures LLM rollout data for RL training.

    Wraps a full turnstile HTTP server. Bind to a random port with the default
    ``listen_addr`` or specify one explicitly.

    Can be used as a context manager::

        with turnstile.Proxy(backend_url="http://localhost:30000", model="Qwen/Qwen2.5-0.5B-Instruct") as proxy:
            # proxy.addr is available here
            ...
        # proxy is stopped automatically
    """

    def __init__(
        self,
        backend_url: str,
        model: str,
        listen_addr: str | None = None,
        return_routed_experts: bool = False,
        sglang_group_cache_namespace: bool = False,
    ) -> None:
        """Create a new proxy instance. Loads the tokenizer but does not start serving.

        Args:
            backend_url: URL of the inference backend (e.g. sglang).
            model: HuggingFace model ID (e.g. ``Qwen/Qwen3-0.6B``) or absolute
                local path to a model directory containing ``tokenizer.json``
                and ``tokenizer_config.json``.
            listen_addr: Bind address (default ``127.0.0.1:0`` for a random port).
            return_routed_experts: Ask SGLang for MoE routing replay data.
            sglang_group_cache_namespace: Send the group ID as SGLang
                ``extra_key`` to isolate the radix-cache namespace.
        """
        ...

    def start(self) -> str:
        """Start serving. Returns the bound ``host:port`` address string."""
        ...

    def stop(self) -> None:
        """Stop the server. Idempotent — safe to call multiple times."""
        ...

    @property
    def addr(self) -> str | None:
        """The bound ``host:port`` address, or ``None`` if not started."""
        ...

    def get_training_sequences(self, group_id: str) -> list[TrainingSequence]:
        """Return merged training sequences for a group (in-process, no HTTP)."""
        ...

    def create_group(self, max_trajectory_tokens: int | None = None) -> str:
        """Create a group and return its generated ID."""
        ...

    def clear_group(self, group_id: str) -> None:
        """Delete all recorded data for a group."""
        ...

    def __enter__(self) -> Proxy: ...
    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> bool: ...
