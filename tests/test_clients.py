import base64
import json
from http.client import IncompleteRead

import pytest

from echoes_of_perception import clients
from echoes_of_perception.clients import APIError, OpenAIImageClient


def test_image_client_sends_configured_quality(monkeypatch) -> None:
    captured = {}
    image_data = base64.b64encode(b"image-bytes").decode("ascii")

    def fake_http_json(method, url, headers, payload, timeout):
        captured.update(payload)
        body = json.dumps({"data": [{"b64_json": image_data}]}).encode("utf-8")
        return body, {"content-type": "application/json"}

    monkeypatch.setattr(clients, "_http_json", fake_http_json)
    client = OpenAIImageClient(
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        model="gpt-image-2",
        quality="low",
    )

    assert client.generate("A test image", "1:1") == b"image-bytes"
    assert captured["quality"] == "low"
    assert captured["size"] == "1024x1024"


def test_transient_520_falls_back_and_retries(monkeypatch) -> None:
    client = OpenAIImageClient(
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        model="gpt-image-2",
        quality="low",
    )
    calls = {"images": 0, "responses": 0}

    def fake_images(prompt, aspect_ratio):
        calls["images"] += 1
        raise APIError("HTTP 520 from https://api.openai.com/v1/images/generations: error code: 520")

    def fake_responses(prompt):
        calls["responses"] += 1
        if calls["responses"] == 1:
            raise APIError("HTTP 520 from https://api.openai.com/v1/responses: error code: 520")
        return b"image-bytes"

    monkeypatch.setattr(client, "_generate_via_images_api", fake_images)
    monkeypatch.setattr(client, "_generate_via_responses_api", fake_responses)
    monkeypatch.setattr(clients.time, "sleep", lambda _: None)

    assert client.generate("A test image", "1:1") == b"image-bytes"
    assert calls == {"images": 2, "responses": 2}


def test_incomplete_response_is_treated_as_transient(monkeypatch) -> None:
    client = OpenAIImageClient(
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        model="gpt-image-2",
        quality="low",
    )
    calls = {"images": 0, "responses": 0}

    def fake_images(prompt, aspect_ratio):
        calls["images"] += 1
        raise APIError("Incomplete response from https://api.openai.com/v1/images/generations: received 0 bytes")

    def fake_responses(prompt):
        calls["responses"] += 1
        if calls["responses"] == 1:
            raise APIError("HTTP 520 from https://api.openai.com/v1/responses: error code: 520")
        return b"image-bytes"

    monkeypatch.setattr(client, "_generate_via_images_api", fake_images)
    monkeypatch.setattr(client, "_generate_via_responses_api", fake_responses)
    monkeypatch.setattr(clients.time, "sleep", lambda _: None)

    assert client.generate("A test image", "1:1") == b"image-bytes"
    assert calls == {"images": 2, "responses": 2}


def test_non_transient_image_failure_raises_fallback_error(monkeypatch) -> None:
    client = OpenAIImageClient(
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        model="gpt-image-2",
        quality="low",
    )

    monkeypatch.setattr(
        client,
        "_generate_via_images_api",
        lambda prompt, aspect_ratio: (_ for _ in ()).throw(APIError("HTTP 400 from images")),
    )
    monkeypatch.setattr(
        client,
        "_generate_via_responses_api",
        lambda prompt: (_ for _ in ()).throw(APIError("HTTP 400 from responses")),
    )

    with pytest.raises(APIError, match="HTTP 400 from responses"):
        client.generate("A test image", "1:1")


def test_http_json_retries_incomplete_read(monkeypatch) -> None:
    class FakeResponse:
        headers = {"Content-Type": "application/json"}

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

        def read(self):
            return b"{\"ok\": true}"

    calls = {"count": 0}

    def fake_urlopen(request, timeout):
        calls["count"] += 1
        if calls["count"] == 1:
            raise IncompleteRead(b"partial", 12)
        return FakeResponse()

    monkeypatch.setattr(clients, "urlopen", fake_urlopen)
    monkeypatch.setattr(clients.time, "sleep", lambda _: None)

    body, headers = clients._http_json(
        "POST",
        "https://api.openai.com/v1/images/generations",
        {},
        {"prompt": "test"},
        30,
    )

    assert body == b"{\"ok\": true}"
    assert headers["content-type"] == "application/json"
    assert calls["count"] == 2
