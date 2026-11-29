"""Minimal Ollama client using its local HTTP API and `requests`."""
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import requests

import config

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_S = 5  # Fail fast when Ollama is not running at all.

# When set, chat() enables model thinking and appends each step's reasoning to this list.
_thinking_capture: ContextVar[list[dict[str, str]] | None] = ContextVar(
    "thinking_capture", default=None
)


@contextmanager
def capture_thinking(enabled: bool = True) -> Iterator[list[dict[str, str]]]:
    """Enable thinking for chat() calls in this block and collect {task, thinking} items."""
    steps: list[dict[str, str]] = []
    token = _thinking_capture.set(steps if enabled else None)
    try:
        yield steps
    finally:
        _thinking_capture.reset(token)


def strip_thinking(text: str) -> str:
    """Remove complete or unbalanced Ollama thinking markers and their content."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # If a closing tag is left over, everything before the last one is reasoning.
    return re.split(r"</think>", text, flags=re.IGNORECASE)[-1].strip()


def split_thinking(text: str) -> tuple[str, str]:
    """Return (answer, inline_thinking) for models that put <think> tags in the content."""
    thoughts = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE)
    return strip_thinking(text), "\n".join(t.strip() for t in thoughts)


def chat(system: str, user: str, temperature: float = 0.0) -> str:
    """Send a message to Ollama and return the response text (thinking removed).

    Inside `capture_thinking()`, the model is allowed to think and its reasoning is
    recorded; otherwise thinking is disabled for speed.
    """
    steps = _thinking_capture.get()
    think = steps is not None
    response = requests.post(
        f"{config.OLLAMA_BASE_URL}/api/chat",
        json={
            "model": config.OLLAMA_THINK_MODEL if think else config.OLLAMA_MODEL,
            "stream": False,
            "think": think,
            "keep_alive": config.OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": temperature,
                "num_ctx": config.OLLAMA_NUM_CTX,
                "num_predict": config.OLLAMA_THINK_MAX_TOKENS if think
                else config.OLLAMA_MAX_TOKENS,
            },
            "messages": [
                # Qwen3's soft switch backs up `think: false` on older Ollama versions.
                {"role": "system", "content": system if think else f"{system}\n/no_think"},
                {"role": "user", "content": user},
            ],
            
        },
        timeout=(CONNECT_TIMEOUT_S,
                 config.OLLAMA_THINK_TIMEOUT_S if think else config.OLLAMA_TIMEOUT_S),
    )
    response.raise_for_status()
    message = response.json()["message"]
    answer, inline_thinking = split_thinking(message["content"])
    if not answer:
        raise requests.RequestException(
            "The model returned no answer (its token budget may have run out while reasoning)."
        )
    answer, inline_thinking = split_thinking(message["content"])
    if steps is not None:
        reasoning = (message.get("thinking") or inline_thinking).strip()
        if reasoning:
            steps.append({"task": system.splitlines()[0][:70], "thinking": reasoning})
    return answer


def embed(text: str) -> list[float]:
    """Return an embedding from Ollama for the first 2000 characters of `text`."""
    response = requests.post(
        f"{config.OLLAMA_BASE_URL}/api/embed",
        json={"model": config.EMBED_MODEL, "input": text[:2000]},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["embeddings"][0]


def is_available() -> bool:
    """Return whether the Ollama server is responding."""
    try:
        return requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=3).ok
    except requests.RequestException:
        return False


def warm_up() -> bool:
    """Load both models into memory and keep them there. Return True on success."""
    requests_to_send = (
        ("/api/generate", {"model": config.OLLAMA_MODEL}),
        ("/api/embed", {"model": config.EMBED_MODEL, "input": "warm up"}),
    )
    try:
        for path, payload in requests_to_send:
            response = requests.post(
                f"{config.OLLAMA_BASE_URL}{path}",
                json={**payload, "keep_alive": config.OLLAMA_KEEP_ALIVE},
                timeout=(CONNECT_TIMEOUT_S, 300),  # The first load can be slow.
            )
            response.raise_for_status()
    except requests.RequestException as error:
        logger.warning("Could not warm up Ollama models: %s", error)
        return False
    return True