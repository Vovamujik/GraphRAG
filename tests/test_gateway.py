import json
import ssl
from unittest.mock import ANY, patch

import pytest

from demo import make_app
from gateway import Gateway, GatewayError, tls_context


def test_macos_empty_trust_store(monkeypatch):
    monkeypatch.setattr("gateway.sys.platform", "darwin")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    with (
        patch("gateway.ssl.create_default_context") as factory,
        patch("gateway.Path.is_file", return_value=True),
    ):
        context = factory.return_value
        context.cert_store_stats.return_value = {"x509_ca": 0}
        tls_context()
        context.load_verify_locations.assert_called_once_with(
            cafile="/etc/ssl/cert.pem"
        )
        context.reset_mock()
        monkeypatch.setenv("SSL_CERT_FILE", "/custom.pem")
        tls_context()
        context.load_verify_locations.assert_not_called()


@pytest.fixture(scope="module")
def client():
    return make_app(Gateway("dummy-credential")).test_client()


def test_opt_in_and_rejection(client):
    info = client.get("/api/info")
    assert b"dummy-credential" not in info.data
    examples = info.get_json()["examples"]
    payload = {"query": examples[0]["query"], "provider": "gateway"}
    with patch("gateway.HTTPSConnection") as connection:
        assert "generation" not in client.post("/api/search", json=payload).get_json()
        payload["generate"] = True
        null = next(e["query"] for e in examples if e["type"] == "null_query")
        skipped = client.post("/api/search", json={**payload, "query": null}).get_json()
        assert skipped["generation"]["total_tokens"] == 0
        connection.assert_not_called()
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(
            {
                "choices": [{"message": {"content": "Yes"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 301,
                    "completion_tokens": 1,
                    "total_tokens": 302,
                },
            }
        )
        raw = client.post("/api/search", json=payload)
        assert b"dummy-credential" not in raw.data
        result = raw.get_json()
        assert result["generation"]["total_tokens"] == 302
        connection.assert_called_once_with(
            "ftii.llm.actcognitive.org", timeout=60, context=ANY
        )
        context = connection.call_args.kwargs["context"]
        assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
        call = connection.return_value.request.call_args
        assert call.args == ("POST", "/v1/chat/completions")
        assert call.kwargs["headers"]["Authorization"] == "Bearer dummy-credential"
        body = json.loads(call.kwargs["body"])
        assert body["model"] == "bonsai2-27b"
        assert result["context"] in body["messages"][1]["content"]
        response.status = 429
        failed = client.post("/api/search", json=payload).get_json()
        assert failed["results"] and "Лимит" in failed["generation_error"]


@pytest.mark.parametrize("status", [200, 302, 401, 500])
def test_errors_are_redacted(status):
    with patch("gateway.HTTPSConnection") as connection:
        response = connection.return_value.getresponse.return_value
        response.status = status
        response.read.return_value = b'{"error":"sensitive"}'
        with pytest.raises(GatewayError) as error:
            Gateway("dummy").complete([], 32)
        assert "sensitive" not in str(error.value)
        assert connection.call_count == 1


def test_local_rate_limit():
    with patch("gateway.HTTPSConnection") as connection:
        connection.return_value.getresponse.return_value.status = 429
        gateway = Gateway("dummy")
        for _ in range(21):
            with pytest.raises(GatewayError):
                gateway.complete([], 32)
        assert connection.call_count == 20


def test_benchmark_resumes_after_interruption(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from benchmark_bonsai import run
    from gateway import GatewayError

    monkeypatch.setattr("benchmark_bonsai.time.sleep", lambda _: None)
    gateway = Mock()
    ok = {
        "choices": [{"message": {"content": "Yes"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 32, "completion_tokens": 1, "total_tokens": 33},
    }
    gateway.complete.side_effect = [ok, GatewayError("busy"), ok]
    query = {"query": "Question", "context": "News", "abstain": False}
    jobs = [
        (1, "generation", query),
        (1, "dense_generation", query),
        (2, "generation", {**query, "abstain": True}),
    ]
    cache = tmp_path / "cache.json"
    target = tmp_path / "results.json"
    with pytest.raises(GatewayError):
        run(jobs, gateway, cache, target)
    assert cache.exists() and not target.exists()
    run(jobs, gateway, cache, target)
    run(jobs, gateway, cache, target)
    assert gateway.complete.call_count == 3
    assert (
        json.loads(target.read_text())["answers"]["2"]["generation"]["status"]
        == "skipped"
    )


def test_benchmark_rejects_incompatible_context(tmp_path):
    from benchmark_bonsai import run
    from gateway import GatewayError

    cache, target = tmp_path / "partial.json", tmp_path / "final.json"
    result = {"query": "A", "context": "", "abstain": True}
    run([(0, "generation", result)], None, cache, target)
    with pytest.raises(ValueError, match="Другой набор"):
        run([(0, "generation", {**result, "query": "B"})], None, cache, target)
    with pytest.raises(GatewayError, match="ключ"):
        run(
            [(1, "generation", {**result, "abstain": False, "context": "News"})],
            None,
            tmp_path / "new.json",
            tmp_path / "other.json",
        )
