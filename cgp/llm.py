"""OpenAI-compatible chat client. Standard library only.

The two settings that fail silently on vLLM-served reasoning models are handled here:
``chat_template_kwargs`` must sit at the top level of the request body (nesting it in
``extra_body`` is accepted and ignored), and ``max_tokens`` must cover the thinking
trace as well as the answer.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MAX_TOKENS = 8000
DEFAULT_TIMEOUT = 600


class EndpointError(RuntimeError):
    """The endpoint is not configured or not reachable."""


class ModelError(RuntimeError):
    """The endpoint answered but returned no usable content."""


def load_env(path=None):
    if path is None:
        home = os.environ.get("HERMES_HOME") or os.path.join(Path.home(), ".hermes")
        path = os.path.join(home, ".env")
    values = {}
    try:
        with open(path, encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    except OSError:
        pass
    return values


def resolve_endpoint(cli_base=None, env=None):
    env = load_env() if env is None else env
    base = cli_base or os.environ.get("SPARK_VLLM_BASE_URL") or env.get("SPARK_VLLM_BASE_URL")
    if not base:
        raise EndpointError("No endpoint configured. Set SPARK_VLLM_BASE_URL or pass --base-url.")
    return base.rstrip("/")


def resolve_key(env=None):
    env = load_env() if env is None else env
    return os.environ.get("SPARK_VLLM_API_KEY") or env.get("SPARK_VLLM_API_KEY") or ""


def _auth(key):
    return {"Authorization": "Bearer " + key} if key else {}


def discover_model(base, key, timeout=30):
    request = urllib.request.Request(base + "/models", headers=_auth(key))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        raise EndpointError(f"{base}/models returned HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise EndpointError(f"{base}/models unreachable: {exc.reason}") from exc
    ids = [item.get("id") for item in payload.get("data", []) if item.get("id")]
    if not ids:
        raise ModelError(f"{base} served no models")
    return ids[0]


def chat(base, key, model, system, user, max_tokens=DEFAULT_MAX_TOKENS,
         temperature=0.1, timeout=DEFAULT_TIMEOUT):
    """One chat completion. Returns (content, metadata)."""
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **_auth(key)},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise ModelError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise EndpointError(f"{base}/chat/completions unreachable: {exc.reason}") from exc

    choice = (payload.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    return (message.get("content") or ""), {
        "finish_reason": choice.get("finish_reason"),
        "usage": payload.get("usage", {}),
        "model": payload.get("model", model),
    }
