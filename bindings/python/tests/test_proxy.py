import sys
import types

import httpx
import pytest

import turnstile


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
QWEN3_VL_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
TINY_RED_PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKElEQVR4nO3NMQEAAAjDMMC/"
    "ZzDBvlRA01vZJvwHAAAAAAAAAAAAbx2jxAE/i2AjOgAAAABJRU5ErkJggg=="
)


def install_fake_multimodal_processor(monkeypatch):
    class FakeImage:
        def convert(self, _mode):
            return self

    pil_module = types.ModuleType("PIL")
    pil_image_module = types.ModuleType("PIL.Image")
    pil_image_module.open = lambda _bytes_io: FakeImage()
    pil_module.Image = pil_image_module
    monkeypatch.setitem(sys.modules, "PIL", pil_module)
    monkeypatch.setitem(sys.modules, "PIL.Image", pil_image_module)

    class FakeGrid:
        def tolist(self):
            return [[1, 16, 16]]

    class FakeNumpy:
        def tobytes(self):
            return bytes(256 * 4)

    class FakePixelValues:
        shape = (256, 1)

        def to(self, _dtype):
            return self

        def contiguous(self):
            return self

        def numpy(self):
            return FakeNumpy()

    class FakeImageProcessor:
        merge_size = 2

        def __call__(self, *args, **kwargs):
            assert args == ()
            assert kwargs["return_tensors"] == "pt"
            assert len(kwargs["images"]) == 1
            return {"image_grid_thw": FakeGrid(), "pixel_values": FakePixelValues()}

    class FakeProcessor:
        image_processor = FakeImageProcessor()

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(model, **kwargs):
            assert model == QWEN3_VL_MODEL
            assert kwargs["trust_remote_code"] is True
            return FakeProcessor()

    transformers_module = types.ModuleType("transformers")
    transformers_module.AutoProcessor = FakeAutoProcessor
    monkeypatch.setitem(sys.modules, "transformers", transformers_module)

    torch_module = types.ModuleType("torch")
    torch_module.float32 = object()
    monkeypatch.setitem(sys.modules, "torch", torch_module)


@pytest.fixture()
def proxy(mock_backend_url):
    p = turnstile.Proxy(
        backend_url=mock_backend_url,
        model=MODEL,
    )
    p.start()
    yield p
    p.stop()


def test_health(proxy):
    resp = httpx.get(f"http://{proxy.addr}/health")
    assert resp.status_code == 200


def test_context_manager(mock_backend_url):
    with turnstile.Proxy(
        backend_url=mock_backend_url,
        model=MODEL,
    ) as p:
        assert p.addr is not None
        resp = httpx.get(f"http://{p.addr}/health")
        assert resp.status_code == 200
    assert p.addr is None


def test_empty_training_sequences(proxy):
    seqs = proxy.get_training_sequences("fresh_group")
    assert seqs == []


def test_create_group(proxy):
    group_id = proxy.create_group(max_trajectory_tokens=4096)
    assert isinstance(group_id, str)
    assert len(group_id) == 36


def test_stop_is_idempotent(proxy):
    proxy.stop()
    proxy.stop()


def test_clear_group_on_empty(proxy):
    proxy.clear_group("nonexistent")


def test_addr_before_start(mock_backend_url):
    p = turnstile.Proxy(
        backend_url=mock_backend_url,
        model=MODEL,
    )
    assert p.addr is None
    p.start()
    assert p.addr is not None
    p.stop()


def test_random_port(mock_backend_url):
    p = turnstile.Proxy(
        backend_url=mock_backend_url,
        model=MODEL,
        listen_addr="127.0.0.1:0",
    )
    p.start()
    assert p.addr is not None
    port = int(p.addr.split(":")[1])
    assert port > 0
    p.stop()


def test_return_routed_experts_constructor_arg(mock_backend_url):
    p = turnstile.Proxy(
        backend_url=mock_backend_url,
        model=MODEL,
        return_routed_experts=True,
    )
    p.start()
    assert p.addr is not None
    p.stop()


def test_sglang_group_cache_namespace_constructor_arg(mock_backend_url):
    p = turnstile.Proxy(
        backend_url=mock_backend_url,
        model=MODEL,
        sglang_group_cache_namespace=True,
    )
    p.start()
    assert p.addr is not None
    p.stop()


def test_multimodal_training_payload_mode_enum():
    assert str(turnstile.MultimodalTrainingPayloadMode.RAW_IMAGE_DATA_ONLY) == "raw_image_data_only"
    assert (
        str(turnstile.MultimodalTrainingPayloadMode.PROCESSED_IMAGE_DATA_ONLY) == "processed_image_data_only"
    )
    assert (
        str(turnstile.MultimodalTrainingPayloadMode.RAW_AND_PROCESSED_IMAGE_DATA)
        == "raw_and_processed_image_data"
    )
    assert turnstile.MultimodalTrainingPayloadMode.RAW_IMAGE_DATA_ONLY.value == "raw_image_data_only"
    assert (
        turnstile.MultimodalTrainingPayloadMode.RAW_IMAGE_DATA_ONLY
        != turnstile.MultimodalTrainingPayloadMode.PROCESSED_IMAGE_DATA_ONLY
    )


def test_multimodal_payload_constructor_accepts_enum(mock_backend_url):
    p = turnstile.Proxy(
        backend_url=mock_backend_url,
        model=MODEL,
        multimodal_training_payload=turnstile.MultimodalTrainingPayloadMode.RAW_IMAGE_DATA_ONLY,
    )
    p.start()
    assert p.addr is not None
    p.stop()


def test_routed_experts_mode_enum():
    assert str(turnstile.RoutedExpertsMode.STRICT) == "strict"
    assert str(turnstile.RoutedExpertsMode.LATEST) == "latest"
    assert turnstile.RoutedExpertsMode.STRICT.value == "strict"
    assert turnstile.RoutedExpertsMode.LATEST.value == "latest"
    assert turnstile.RoutedExpertsMode.STRICT != turnstile.RoutedExpertsMode.LATEST


def test_routed_experts_mode_constructor_accepts_enum(mock_backend_url):
    p = turnstile.Proxy(
        backend_url=mock_backend_url,
        model=MODEL,
        return_routed_experts=True,
        routed_experts_mode=turnstile.RoutedExpertsMode.LATEST,
    )
    p.start()
    assert p.addr is not None
    p.stop()


def test_response_parser_constructor_arg(mock_backend_url):
    p = turnstile.Proxy(
        backend_url=mock_backend_url,
        model=MODEL,
        response_parser="qwen_sglang",
    )
    p.start()
    assert p.addr is not None
    p.stop()


def test_context_manager_handles_image_chat_completion(mock_backend, monkeypatch):
    install_fake_multimodal_processor(monkeypatch)

    with turnstile.Proxy(
        backend_url=mock_backend.url,
        model=QWEN3_VL_MODEL,
    ) as proxy:
        group_id = proxy.create_group(max_trajectory_tokens=4096)
        resp = httpx.post(
            f"http://{proxy.addr}/group/{group_id}/v1/chat/completions",
            json={
                "model": QWEN3_VL_MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": TINY_RED_PNG_DATA_URL},
                            },
                            {"type": "text", "text": "What color is this?"},
                        ],
                    }
                ],
                "max_tokens": 1,
            },
            timeout=30,
        )

    assert resp.status_code == 200, resp.text
    assert len(mock_backend.generate_requests) == 1
    backend_request = mock_backend.generate_requests[0]
    assert backend_request["image_data"] == [TINY_RED_PNG_DATA_URL]
    assert backend_request["return_logprob"] is True


def test_multimodal_payload_constructor_rejects_string(mock_backend_url):
    with pytest.raises(TypeError):
        turnstile.Proxy(
            backend_url=mock_backend_url,
            model=MODEL,
            multimodal_training_payload="processed_image_data_only",
        )


def test_routed_experts_mode_constructor_rejects_string(mock_backend_url):
    with pytest.raises(TypeError):
        turnstile.Proxy(
            backend_url=mock_backend_url,
            model=MODEL,
            routed_experts_mode="latest",
        )


def test_invalid_response_parser_constructor_arg(mock_backend_url):
    with pytest.raises(RuntimeError, match="invalid response parser"):
        turnstile.Proxy(
            backend_url=mock_backend_url,
            model=MODEL,
            response_parser="strict",
        )
