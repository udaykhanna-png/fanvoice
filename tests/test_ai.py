"""Tests for backend/ai.py. Mocks only: nothing here reaches Ollama or the network.

The real ollama.Client is used, but its HTTP layer is swapped for an
httpx.MockTransport, so every request is answered (or failed) by a fake handler
in this file. A test that sends a request without setting a fake reply fails.
"""

import json
import re
from pathlib import Path

import httpx
import ollama
import pytest

from backend import ai
from backend.ai import AIError, ask_model, get_model_name

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
SECRET_COMMENT = "ZZQ-private-comment-text-7781"


class FakeOllama:
    """Stands in for the Ollama server. Records every request it receives."""

    def __init__(self) -> None:
        self.handler = None
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.handler is None:
            raise AssertionError("A test tried to reach Ollama without a fake reply.")
        return self.handler(request)

    def reply_with(self, content: str | None) -> None:
        message: dict = {"role": "assistant"}
        if content is not None:
            message["content"] = content
        body = {"model": "gemma4:e4b", "message": message, "done": True}
        self.handler = lambda request: httpx.Response(200, json=body)

    def fail_with(self, exc: Exception) -> None:
        def raise_it(request: httpx.Request) -> httpx.Response:
            raise exc

        self.handler = raise_it

    def status(self, code: int, error: str) -> None:
        self.handler = lambda request: httpx.Response(code, json={"error": error})

    def sent_body(self) -> dict:
        assert len(self.requests) == 1
        return json.loads(self.requests[0].content)


@pytest.fixture(autouse=True)
def fake_ollama(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeOllama:
    fake = FakeOllama()
    real_client = ollama.Client

    def make_client(*args, **kwargs):
        return real_client(*args, transport=httpx.MockTransport(fake.handle), **kwargs)

    monkeypatch.setattr(ai.ollama, "Client", make_client)
    # No real .env: point at an empty temp folder.
    monkeypatch.setattr(ai, "ENV_FILE", tmp_path / ".env")
    # setenv first so monkeypatch remembers the variable and removes anything
    # load_dotenv adds during the test.
    monkeypatch.setenv(ai.MODEL_ENV_VAR, "placeholder")
    monkeypatch.delenv(ai.MODEL_ENV_VAR)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    return fake


# --- Normal replies -------------------------------------------------------


def test_returns_raw_reply_unchanged(fake_ollama: FakeOllama) -> None:
    fake_ollama.reply_with("  content request\n")
    assert ask_model("Sort this comment.") == "  content request\n"


def test_sends_one_prompt_with_temperature_zero_and_seed(fake_ollama: FakeOllama) -> None:
    fake_ollama.reply_with("praise")
    ask_model("Sort this comment.")
    body = fake_ollama.sent_body()
    assert body["model"] == "gemma4:e4b"
    assert body["messages"] == [{"role": "user", "content": "Sort this comment."}]
    assert body["options"]["temperature"] == 0
    assert body["options"]["seed"] == ai.SEED
    assert body["stream"] is False


def test_always_talks_to_localhost(
    fake_ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "http://example.com:11434")
    fake_ollama.reply_with("praise")
    ask_model("Sort this comment.")
    url = fake_ollama.requests[0].url
    assert url.host == "127.0.0.1"
    assert url.port == 11434


def test_reply_without_text_returns_empty_string(fake_ollama: FakeOllama) -> None:
    fake_ollama.reply_with(None)
    assert ask_model("Sort this comment.") == ""


# --- The model setting ----------------------------------------------------


def test_default_model_when_no_setting() -> None:
    assert get_model_name() == "gemma4:e4b"


def test_model_from_environment(
    fake_ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ai.MODEL_ENV_VAR, "gemma4:e2b")
    fake_ollama.reply_with("praise")
    ask_model("Sort this comment.")
    assert fake_ollama.sent_body()["model"] == "gemma4:e2b"


def test_model_from_dotenv_file(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(f"{ai.MODEL_ENV_VAR}=gemma4:e2b\n")
    assert get_model_name() == "gemma4:e2b"


def test_blank_setting_falls_back_to_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ai.MODEL_ENV_VAR, "   ")
    assert get_model_name() == "gemma4:e4b"


def test_unknown_model_setting_is_refused(
    fake_ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ai.MODEL_ENV_VAR, "gpt-4o")
    with pytest.raises(AIError, match="gemma4:e4b, gemma4:e2b"):
        ask_model("Sort this comment.")
    assert fake_ollama.requests == []


def test_unknown_model_argument_is_refused(fake_ollama: FakeOllama) -> None:
    with pytest.raises(AIError, match="not allowed"):
        ask_model("Sort this comment.", model="llama3")
    assert fake_ollama.requests == []


def test_model_argument_overrides_setting(fake_ollama: FakeOllama) -> None:
    fake_ollama.reply_with("praise")
    ask_model("Sort this comment.", model="gemma4:e2b")
    assert fake_ollama.sent_body()["model"] == "gemma4:e2b"


# --- Errors ---------------------------------------------------------------


def test_model_not_running_gives_clear_message(fake_ollama: FakeOllama) -> None:
    # httpx.ConnectError is what happens when nothing listens on the port;
    # the ollama package turns it into ConnectionError, and ai.py into AIError.
    fake_ollama.fail_with(httpx.ConnectError("Connection refused"))
    with pytest.raises(AIError) as caught:
        ask_model("Sort this comment.")
    message = str(caught.value)
    assert "Ollama is not running" in message
    assert "ollama serve" in message


def test_model_not_pulled_gives_pull_advice(fake_ollama: FakeOllama) -> None:
    fake_ollama.status(404, "model 'gemma4:e4b' not found")
    with pytest.raises(AIError, match=re.escape("ollama pull gemma4:e4b")):
        ask_model("Sort this comment.")


def test_other_ollama_error_shows_status(fake_ollama: FakeOllama) -> None:
    fake_ollama.status(500, "out of memory")
    with pytest.raises(AIError, match="status 500"):
        ask_model("Sort this comment.")


def test_timeout_gives_clear_message(fake_ollama: FakeOllama) -> None:
    fake_ollama.fail_with(httpx.ReadTimeout("timed out"))
    with pytest.raises(AIError, match="did not answer within"):
        ask_model("Sort this comment.")


def test_dropped_connection_gives_clear_message(fake_ollama: FakeOllama) -> None:
    fake_ollama.fail_with(httpx.RemoteProtocolError("peer closed connection"))
    with pytest.raises(AIError, match="Lost the connection"):
        ask_model("Sort this comment.")


@pytest.mark.parametrize("prompt", ["", "   \n", None, 42])
def test_empty_or_non_text_prompt_is_refused(fake_ollama: FakeOllama, prompt) -> None:
    with pytest.raises(ValueError):
        ask_model(prompt)
    assert fake_ollama.requests == []


# --- Privacy and rules ----------------------------------------------------


@pytest.mark.parametrize(
    "setup",
    [
        lambda f: f.fail_with(httpx.ConnectError("refused")),
        lambda f: f.status(404, "model not found"),
        lambda f: f.status(500, "boom"),
        lambda f: f.fail_with(httpx.ReadTimeout("timed out")),
    ],
)
def test_prompt_never_in_error_or_console(
    fake_ollama: FakeOllama, capsys: pytest.CaptureFixture, setup
) -> None:
    setup(fake_ollama)
    with pytest.raises(AIError) as caught:
        ask_model(f"Sort this comment: {SECRET_COMMENT}")
    assert SECRET_COMMENT not in str(caught.value)
    assert caught.value.__cause__ is None
    captured = capsys.readouterr()
    assert SECRET_COMMENT not in captured.out
    assert SECRET_COMMENT not in captured.err


def test_successful_call_prints_nothing(
    fake_ollama: FakeOllama, capsys: pytest.CaptureFixture
) -> None:
    fake_ollama.reply_with("praise")
    ask_model(f"Sort this comment: {SECRET_COMMENT}")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_no_other_backend_file_imports_ollama() -> None:
    pattern = re.compile(r"^\s*(import\s+ollama|from\s+ollama)\b", re.MULTILINE)
    offenders = [
        str(path.relative_to(BACKEND_DIR))
        for path in BACKEND_DIR.rglob("*.py")
        if path.name != "ai.py" or path.parent != BACKEND_DIR
        if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_only_local_gemma_models_allowed() -> None:
    assert ai.ALLOWED_MODELS == ("gemma4:e4b", "gemma4:e2b")
    assert ai.DEFAULT_MODEL in ai.ALLOWED_MODELS
    assert ai.OLLAMA_HOST.startswith("http://127.0.0.1:")


# --- Keeping the model loaded, and asking what is installed (no prompt) -------------------------


def test_the_model_is_kept_loaded_between_calls(fake_ollama: FakeOllama) -> None:
    fake_ollama.reply_with("praise")
    ask_model("Sort this comment.")
    assert fake_ollama.sent_body()["keep_alive"] == ai.KEEP_ALIVE == "30m"


def _tags(*names: str):
    body = {"models": [{"model": name, "name": name, "size": 1, "digest": "x"} for name in names]}
    return lambda request: httpx.Response(200, json=body)


def test_check_ollama_lists_only_the_allowed_models_in_the_allowed_order(fake_ollama: FakeOllama) -> None:
    fake_ollama.handler = _tags("llama3:8b", "gemma4:e2b", "gemma4:e4b")
    assert ai.check_ollama() == {"running": True, "installed": ["gemma4:e4b", "gemma4:e2b"]}
    assert len(fake_ollama.requests) == 1
    assert fake_ollama.requests[0].method == "GET" and not fake_ollama.requests[0].content


def test_check_ollama_with_no_models_installed(fake_ollama: FakeOllama) -> None:
    fake_ollama.handler = _tags()
    assert ai.check_ollama() == {"running": True, "installed": []}


def test_check_ollama_when_it_is_not_running(fake_ollama: FakeOllama) -> None:
    fake_ollama.fail_with(httpx.ConnectError("refused"))
    assert ai.check_ollama() == {"running": False, "installed": []}


@pytest.mark.parametrize("error", [httpx.ReadTimeout("slow"), httpx.RemoteProtocolError("dropped")])
def test_check_ollama_never_raises(fake_ollama: FakeOllama, error: Exception) -> None:
    fake_ollama.fail_with(error)
    assert ai.check_ollama()["running"] is False


def test_check_ollama_when_ollama_returns_an_error(fake_ollama: FakeOllama) -> None:
    fake_ollama.status(500, "boom")
    assert ai.check_ollama() == {"running": False, "installed": []}
