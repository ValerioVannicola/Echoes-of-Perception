import base64
import json

from echoes_of_perception import clients
from echoes_of_perception.clients import OpenAIImageClient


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
