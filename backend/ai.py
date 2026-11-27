"""The only file that talks to the local AI model (Gemma 4 through Ollama).

It sends one prompt and returns the model's raw text reply. It never counts,
scores or picks a group; sorter.py and report.py do that with the reply.
It prints nothing, and no error message ever contains the prompt, because the
prompt will hold comment text.

The model name comes from one setting, FANVOICE_MODEL, read from the
environment or from the project's .env file. Default: gemma4:e4b.
"""

import os
from pathlib import Path

import httpx
import ollama
from dotenv import load_dotenv

MODEL_ENV_VAR: str = "FANVOICE_MODEL"
DEFAULT_MODEL: str = "gemma4:e4b"
ALLOWED_MODELS: tuple[str, ...] = ("gemma4:e4b", "gemma4:e2b")

# Always this laptop. Passed explicitly so an OLLAMA_HOST setting cannot send
# comments to another machine.
OLLAMA_HOST: str = "http://127.0.0.1:11434"

TEMPERATURE: float = 0
SEED: int = 42
TIMEOUT_SECONDS: float = 120

ENV_FILE: Path = Path(__file__).resolve().parent.parent / ".env"

MAX_ERROR_CHARS: int = 200


class AIError(RuntimeError):
    """A problem with the model, explained in one plain sentence."""


def _check_model(name: str) -> str:
    if name not in ALLOWED_MODELS:
        allowed = ", ".join(ALLOWED_MODELS)
        raise AIError(
            f"Model {name!r} is not allowed. Set {MODEL_ENV_VAR} to one of: {allowed}."
        )
    return name


def get_model_name() -> str:
    """Return the model name from FANVOICE_MODEL (environment or .env), or the default."""
    # override=False: a value already set in the environment wins over .env.
    load_dotenv(ENV_FILE, override=False)
    name = os.getenv(MODEL_ENV_VAR, "").strip()
    return _check_model(name or DEFAULT_MODEL)


def ask_model(prompt: str, model: str | None = None) -> str:
    """Send one prompt to the local model and return its reply text unchanged.

    `model` overrides the setting (for comparing e4b and e2b); it must be one of
    ALLOWED_MODELS. Raises ValueError for an empty prompt and AIError for any
    problem reaching or running the model.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("The prompt must be a non-empty string.")

    name = _check_model(model.strip()) if model is not None else get_model_name()

    client = ollama.Client(
        host=OLLAMA_HOST, timeout=TIMEOUT_SECONDS, follow_redirects=False
    )
    try:
        response = client.chat(
            model=name,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": TEMPERATURE, "seed": SEED},
        )
    except ConnectionError:
        # The ollama package raises the built-in ConnectionError when nothing
        # is listening on the host.
        raise AIError(
            f"Ollama is not running at {OLLAMA_HOST}. Start the Ollama app or run "
            "'ollama serve', then try again."
        ) from None
    except ollama.ResponseError as err:
        reason = str(err.error)[:MAX_ERROR_CHARS]
        if err.status_code == 404 or "not found" in reason.lower():
            raise AIError(
                f"Model {name!r} is not installed in Ollama. Run 'ollama pull {name}', "
                f"or set {MODEL_ENV_VAR} to the other allowed model in .env."
            ) from None
        raise AIError(
            f"Ollama returned an error (status {err.status_code}): {reason}"
        ) from None
    except httpx.TimeoutException:
        raise AIError(
            f"Model {name!r} did not answer within {TIMEOUT_SECONDS:g} seconds."
        ) from None
    except httpx.TransportError:
        # Any other network-level failure, e.g. Ollama stopped mid-reply.
        raise AIError(
            f"Lost the connection to Ollama at {OLLAMA_HOST}. Check that it is still running."
        ) from None

    content = response.message.content
    return content if content is not None else ""
