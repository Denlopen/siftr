"""Thin wrapper around the local Ollama server. No cloud calls, ever."""

from __future__ import annotations

import json

import httpx
import ollama

DEFAULT_TIMEOUT_SECONDS = 30


class OllamaError(Exception):
    """Raised when the Ollama server is unreachable or returns something
    unusable. classifier.py's OllamaClassifier catches this and treats it
    as a confidence-0.0 Suggestion, the same as any other below-threshold
    suggestion - a down or misbehaving local model must never crash a run.
    """


def classify_json(model: str, prompt: str, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS) -> dict:
    """Call Ollama in JSON mode and return the parsed response.

    Raises OllamaError rather than guessing at anything malformed: an
    unreachable server, a non-2xx response, or content that isn't valid
    JSON.
    """
    return _chat_json(model, [{"role": "user", "content": prompt}], timeout_seconds)


def classify_image(
    model: str, prompt: str, image_bytes: bytes, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
) -> dict:
    """Same contract as classify_json, but for a vision-capable model
    reading an image (a rendered page from a scanned/text-less PDF) instead
    of a text snippet.
    """
    return _chat_json(model, [{"role": "user", "content": prompt, "images": [image_bytes]}], timeout_seconds)


def _chat_json(model: str, messages: list[dict], timeout_seconds: float) -> dict:
    client = ollama.Client(timeout=timeout_seconds)
    try:
        response = client.chat(model=model, messages=messages, format="json")
    except (ollama.ResponseError, ConnectionError, httpx.HTTPError) as e:
        raise OllamaError(f"could not get a response from ollama (model {model!r}): {e}") from e

    content = response.message.content
    try:
        return json.loads(content or "")
    except json.JSONDecodeError as e:
        raise OllamaError(f"ollama returned non-JSON content: {content!r}") from e


def ensure_model_available(model: str, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS) -> None:
    """Raise OllamaError up front if the server is unreachable or the model
    isn't pulled, instead of discovering it one classify_json() call at a
    time - a run where every single file fails the same way should say so
    once before scanning, not fail silently file by file.
    """
    client = ollama.Client(timeout=timeout_seconds)
    try:
        client.show(model)
    except (ollama.ResponseError, ConnectionError, httpx.HTTPError) as e:
        raise OllamaError(f"ollama model {model!r} isn't available: {e}") from e
