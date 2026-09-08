import httpx
import ollama
import pytest

from siftr.ai.ollama_client import OllamaError, classify_image, classify_json, ensure_model_available


class _FakeMessage:
    def __init__(self, content: str):
        self.content = content


class _FakeResponse:
    def __init__(self, content: str):
        self.message = _FakeMessage(content)


def test_valid_json_response_is_parsed(monkeypatch):
    monkeypatch.setattr(
        ollama.Client, "chat", lambda self, **kwargs: _FakeResponse('{"category": "Images/Photos"}')
    )

    result = classify_json("llama3.2", "some prompt")

    assert result == {"category": "Images/Photos"}


def test_non_json_content_raises_ollama_error(monkeypatch):
    monkeypatch.setattr(ollama.Client, "chat", lambda self, **kwargs: _FakeResponse("not json at all"))

    with pytest.raises(OllamaError):
        classify_json("llama3.2", "some prompt")


def test_server_error_response_raises_ollama_error(monkeypatch):
    def _boom(self, **kwargs):
        raise ollama.ResponseError("model not found", 404)

    monkeypatch.setattr(ollama.Client, "chat", _boom)

    with pytest.raises(OllamaError):
        classify_json("llama3.2", "some prompt")


def test_unreachable_server_raises_ollama_error(monkeypatch):
    def _boom(self, **kwargs):
        raise ConnectionError("could not connect to ollama")

    monkeypatch.setattr(ollama.Client, "chat", _boom)

    with pytest.raises(OllamaError):
        classify_json("llama3.2", "some prompt")


def test_transport_timeout_raises_ollama_error(monkeypatch):
    def _boom(self, **kwargs):
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr(ollama.Client, "chat", _boom)

    with pytest.raises(OllamaError):
        classify_json("llama3.2", "some prompt")


# --- classify_image (vision model reading a rendered scanned-PDF page) ----


def test_classify_image_sends_the_image_bytes_to_ollama(monkeypatch):
    seen_messages = []

    def _fake_chat(self, **kwargs):
        seen_messages.extend(kwargs["messages"])
        return _FakeResponse('{"category": "Documents/Invoices"}')

    monkeypatch.setattr(ollama.Client, "chat", _fake_chat)

    result = classify_image("llama3.2-vision", "some prompt", b"\xff\xd8fakejpegbytes")

    assert result == {"category": "Documents/Invoices"}
    assert seen_messages == [{"role": "user", "content": "some prompt", "images": [b"\xff\xd8fakejpegbytes"]}]


def test_classify_image_wraps_a_server_error_the_same_as_classify_json(monkeypatch):
    def _boom(self, **kwargs):
        raise ollama.ResponseError("model not found", 404)

    monkeypatch.setattr(ollama.Client, "chat", _boom)

    with pytest.raises(OllamaError):
        classify_image("llama3.2-vision", "some prompt", b"fakebytes")


# --- ensure_model_available (the fail-fast check run() does before a scan) --


def test_ensure_model_available_is_silent_when_the_model_exists(monkeypatch):
    monkeypatch.setattr(ollama.Client, "show", lambda self, model: object())

    ensure_model_available("llama3.1:8b-instruct-q4_K_M")  # must not raise


def test_ensure_model_available_raises_for_a_model_that_is_not_pulled(monkeypatch):
    def _boom(self, model):
        raise ollama.ResponseError(f"model {model!r} not found", 404)

    monkeypatch.setattr(ollama.Client, "show", _boom)

    with pytest.raises(OllamaError):
        ensure_model_available("no-such-model")


def test_ensure_model_available_raises_when_the_server_is_unreachable(monkeypatch):
    def _boom(self, model):
        raise ConnectionError("could not connect to ollama")

    monkeypatch.setattr(ollama.Client, "show", _boom)

    with pytest.raises(OllamaError):
        ensure_model_available("llama3.1:8b-instruct-q4_K_M")


# --- timeout_seconds is threaded through to the real ollama.Client --------


def test_classify_json_passes_timeout_seconds_to_the_client(monkeypatch):
    seen_timeouts = []
    real_init = ollama.Client.__init__

    def _spy_init(self, *args, **kwargs):
        seen_timeouts.append(kwargs.get("timeout"))
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(ollama.Client, "__init__", _spy_init)
    monkeypatch.setattr(ollama.Client, "chat", lambda self, **kwargs: _FakeResponse("{}"))

    classify_json("llama3.2", "some prompt", timeout_seconds=7)

    assert seen_timeouts == [7]


def test_ensure_model_available_passes_timeout_seconds_to_the_client(monkeypatch):
    seen_timeouts = []
    real_init = ollama.Client.__init__

    def _spy_init(self, *args, **kwargs):
        seen_timeouts.append(kwargs.get("timeout"))
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(ollama.Client, "__init__", _spy_init)
    monkeypatch.setattr(ollama.Client, "show", lambda self, model: object())

    ensure_model_available("llama3.2", timeout_seconds=12)

    assert seen_timeouts == [12]


def test_a_rambling_non_json_response_is_truncated_in_the_error(monkeypatch):
    # A model that ignores format="json" returns its whole reasoning
    # monologue, and siftr printed all of it in the failure report - one
    # bad file buried every other line of output. Observed directly with
    # granite4.2:8b: several hundred words ending in a \\boxed{} answer.
    monologue = "The file appears to be an archive. " * 60
    monkeypatch.setattr(ollama.Client, "chat", lambda self, **kwargs: _FakeResponse(monologue))

    with pytest.raises(OllamaError) as excinfo:
        classify_json("llama3.2", "some prompt")

    message = str(excinfo.value)
    assert len(message) < 400
    assert "The file appears to be an archive." in message  # enough to recognise it
    assert "chars total" in message  # and says how much was elided


def test_a_short_non_json_response_is_shown_in_full(monkeypatch):
    monkeypatch.setattr(ollama.Client, "chat", lambda self, **kwargs: _FakeResponse("not json"))

    with pytest.raises(OllamaError) as excinfo:
        classify_json("llama3.2", "some prompt")

    assert "not json" in str(excinfo.value)
    assert "chars total" not in str(excinfo.value)
