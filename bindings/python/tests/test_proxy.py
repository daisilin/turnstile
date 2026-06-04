import httpx
import pytest

import turnstile


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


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
