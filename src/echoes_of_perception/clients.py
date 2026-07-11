from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from http.client import IncompleteRead
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class APIError(RuntimeError):
    pass


def _data_url(image_bytes: bytes, mime_type: str) -> str:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _extract_text(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        if isinstance(payload.get("output_text"), str):
            return payload["output_text"]
        if isinstance(payload.get("choices"), list) and payload["choices"]:
            choice = payload["choices"][0]
            if isinstance(choice, dict):
                message = choice.get("message") or {}
                content = message.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    text_parts = []
                    for item in content:
                        if isinstance(item, dict) and isinstance(item.get("text"), str):
                            text_parts.append(item["text"])
                    if text_parts:
                        return "".join(text_parts)
        output = payload.get("output")
        if isinstance(output, list):
            text_parts = []
            for item in output:
                if not isinstance(item, dict):
                    continue
                content = item.get("content")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            text_parts.append(part["text"])
                elif isinstance(content, str):
                    text_parts.append(content)
            if text_parts:
                return "".join(text_parts)
    raise APIError("Unable to extract text from API response")


def _load_json_from_text(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise APIError(f"Model did not return valid JSON: {text[:200]}") from exc


def _http_json(
    method: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None,
    timeout: float,
) -> tuple[bytes, dict[str, str]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(url, data=data, headers=headers, method=method)
    retryable = {429, 500, 502, 503, 504, 520}
    delay = 1.0
    try:
        for attempt in range(3):
            try:
                with urlopen(request, timeout=timeout) as response:
                    body = response.read()
                    response_headers = {
                        key.lower(): value for key, value in response.headers.items()
                    }
                    return body, response_headers
            except IncompleteRead as exc:
                if attempt < 2:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise APIError(
                    f"Incomplete response from {url}: received {len(exc.partial)} bytes"
                ) from exc
            except HTTPError as exc:
                body = exc.read() if exc.fp else b""
                message = body.decode("utf-8", errors="replace")[:300]
                if exc.code in retryable and attempt < 2:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise APIError(f"HTTP {exc.code} from {url}: {message}") from exc
    except HTTPError as exc:
        body = exc.read() if exc.fp else b""
        message = body.decode("utf-8", errors="replace")[:300]
        raise APIError(f"HTTP {exc.code} from {url}: {message}") from exc
    except URLError as exc:
        raise APIError(f"Cannot reach {url}: {exc.reason}") from exc


def _is_transient_http_error(error: APIError) -> bool:
    text = str(error).lower()
    return any(
        signal in text
        for signal in (
            "http 429",
            "http 500",
            "http 502",
            "http 503",
            "http 504",
            "http 520",
            "incomplete response",
            "cannot reach",
        )
    )


@dataclass
class OpenAIChatJSONClient:
    base_url: str
    api_key: str
    model: str
    timeout: float = 180.0
    temperature: float | None = None

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def close(self) -> None:
        return None

    def _post(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        url = self.base_url.rstrip("/") + "/chat/completions"
        delay = 1.0
        last_error: APIError | None = None
        for attempt in range(3):
            try:
                body, _headers = _http_json("POST", url, self._headers(), payload, self.timeout)
                return json.loads(body.decode("utf-8"))
            except (APIError, json.JSONDecodeError) as exc:
                last_error = exc if isinstance(exc, APIError) else APIError(str(exc))
                if attempt == 2 or not _is_transient_http_error(last_error):
                    break
                time.sleep(delay)
                delay *= 2
        raise APIError(f"OpenAI request failed: {last_error}") from last_error

    def generate_from_image(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str,
    ) -> dict[str, Any]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _data_url(image_bytes, mime_type)}},
                ],
            }
        ]
        return _load_json_from_text(_extract_text(self._post(messages)))

    def generate_from_text(self, prompt: str) -> dict[str, Any]:
        messages = [{"role": "user", "content": prompt}]
        return _load_json_from_text(_extract_text(self._post(messages)))


@dataclass
class OpenAIImageClient:
    base_url: str
    api_key: str
    model: str
    quality: str = "auto"
    timeout: float = 300.0

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def close(self) -> None:
        return None

    def _size_from_aspect_ratio(self, aspect_ratio: str | None) -> str | None:
        if aspect_ratio == "1:1":
            return "1024x1024"
        if aspect_ratio == "3:2":
            return "1536x1024"
        if aspect_ratio == "2:3":
            return "1024x1536"
        return None

    def _decode_image_bytes(self, body: bytes, headers: dict[str, str]) -> bytes:
        content_type = headers.get("content-type", "")
        if "image/" in content_type:
            return body

        payload = json.loads(body.decode("utf-8"))
        if isinstance(payload, dict):
            for key in ("image_base64", "b64_json", "base64"):
                value = payload.get(key)
                if isinstance(value, str) and value:
                    return base64.b64decode(value)
            data = payload.get("data")
            if isinstance(data, list) and data:
                first = data[0]
                if isinstance(first, dict):
                    if isinstance(first.get("b64_json"), str):
                        return base64.b64decode(first["b64_json"])
                    if isinstance(first.get("image_base64"), str):
                        return base64.b64decode(first["image_base64"])
                    if isinstance(first.get("url"), str):
                        download_body, download_headers = _http_json(
                            "GET", first["url"], {}, None, self.timeout
                        )
                        return self._decode_image_bytes(download_body, download_headers)
            if isinstance(payload.get("image"), str):
                value = payload["image"]
                if value.startswith("http"):
                    download_body, download_headers = _http_json(
                        "GET", value, {}, None, self.timeout
                    )
                    return self._decode_image_bytes(download_body, download_headers)
        raise APIError("OpenAI image response did not include image bytes")

    def _generate_via_images_api(self, prompt: str, aspect_ratio: str | None) -> bytes:
        payload: dict[str, Any] = {"model": self.model, "prompt": prompt}
        size = self._size_from_aspect_ratio(aspect_ratio)
        if size:
            payload["size"] = size
        payload["quality"] = self.quality
        body, headers = _http_json(
            "POST",
            self.base_url.rstrip("/") + "/images/generations",
            self._headers(),
            payload,
            self.timeout,
        )
        return self._decode_image_bytes(body, headers)

    def _generate_via_responses_api(self, prompt: str) -> bytes:
        payload = {
            "model": "gpt-5.4",
            "input": prompt,
            "tools": [{"type": "image_generation", "action": "generate"}],
        }
        body, _headers = _http_json(
            "POST",
            self.base_url.rstrip("/") + "/responses",
            self._headers(),
            payload,
            self.timeout,
        )
        data = json.loads(body.decode("utf-8"))
        if isinstance(data, dict):
            output = data.get("output")
            if isinstance(output, list):
                for item in output:
                    if (
                        isinstance(item, dict)
                        and item.get("type") == "image_generation_call"
                        and isinstance(item.get("result"), str)
                    ):
                        return base64.b64decode(item["result"])
        raise APIError("OpenAI response did not include image bytes")

    def generate(self, prompt: str, aspect_ratio: str | None = None) -> bytes:
        delay = 2.0
        last_error: APIError | None = None
        for attempt in range(4):
            try:
                return self._generate_via_images_api(prompt, aspect_ratio)
            except APIError as exc:
                last_error = exc
                if not _is_transient_http_error(exc):
                    try:
                        return self._generate_via_responses_api(prompt)
                    except APIError as fallback_exc:
                        raise fallback_exc from exc

            try:
                return self._generate_via_responses_api(prompt)
            except APIError as exc:
                last_error = exc
                if attempt == 3 or not _is_transient_http_error(exc):
                    break

            time.sleep(delay)
            delay *= 2

        raise APIError(f"OpenAI image generation failed: {last_error}") from last_error
