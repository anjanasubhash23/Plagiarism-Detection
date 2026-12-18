"""The one module that talks to an LLM. Every response is cached on disk.

    from srot import llm
    text = llm.complete("Translate ...", system="You are a translator.")

Configuration comes from environment variables, optionally loaded from `.env`:
    SROT_LLM_PROVIDER   "anthropic" (default; the only provider implemented so far)
    SROT_LLM_MODEL      default "claude-opus-5-5"
    SROT_LLM_OFFLINE    "1" = never call the API; a cache miss raises LLMUnavailable
    SROT_LLM_CACHE_DIR  default data/llm_cache
    ANTHROPIC_API_KEY   read by the Anthropic SDK itself

Why the cache (DECISIONS.md D22): current models don't accept a temperature setting, so
the same prompt can give different answers on different runs. Caching the first answer is
what makes attacks and evaluations reproducible. It also makes re-runs free and lets
the benchmark run offline. The cache is committed to git.
"""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_VERSION = 1  # bump to invalidate every cached answer (e.g. after a prompt-format change)


class LLMUnavailable(RuntimeError):
    """No cached answer and no way to get one (offline, no credentials, unknown provider)."""


class LLMRefusal(RuntimeError):
    """The model declined the request."""


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env reader: KEY=VALUE lines, # comments. Real env vars take precedence.

    About 10 lines, so we don't add python-dotenv as a dependency.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _settings() -> dict[str, str]:
    load_dotenv()
    return {
        "provider": os.environ.get("SROT_LLM_PROVIDER", "anthropic"),
        "model": os.environ.get("SROT_LLM_MODEL", "claude-opus-5-5"),
    }


def current_model() -> str:
    return _settings()["model"]


def cache_dir() -> Path:
    load_dotenv()
    return Path(os.environ.get("SROT_LLM_CACHE_DIR", ROOT / "data" / "llm_cache"))


def complete(prompt: str, system: str = "", effort: str = "low") -> str:
    """Return the model's text answer, from the cache if this exact request was seen before.

    The cache key covers everything that could change the answer: provider, model,
    system prompt, user prompt, effort level and CACHE_VERSION.
    """
    request = {
        **_settings(),
        "system": system,
        "prompt": prompt,
        "effort": effort,
        "cache_version": CACHE_VERSION,
    }
    digest = hashlib.sha256(
        json.dumps(request, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    path = cache_dir() / f"{digest[:2]}/{digest}.json"

    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["response"]
    if os.environ.get("SROT_LLM_OFFLINE") == "1":
        raise LLMUnavailable("SROT_LLM_OFFLINE=1 and this request is not in the cache")

    response = _call_provider(request)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"request": request, "response": response}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    return response


def _call_provider(request: dict[str, str]) -> str:
    if request["provider"] == "anthropic":
        return _call_anthropic(request)
    raise LLMUnavailable(f"unknown SROT_LLM_PROVIDER: {request['provider']!r}")


def _call_anthropic(request: dict[str, str]) -> str:
    # Imported here so that cached/offline runs never need the SDK to find credentials.
    import anthropic

    try:
        client = anthropic.Anthropic()
        response = client.beta.messages.create(
            model=request["model"],
            max_tokens=16000,
            system=request["system"],
            messages=[{"role": "user", "content": request["prompt"]}],
            # Effort controls how hard the model thinks; rewriting one Hindi sentence is a
            # simple task, so "low" keeps calls fast and cheap.
            output_config={"effort": request["effort"]},
            # If a safety classifier declines, the API retries on a fallback model
            # within the same call instead of failing.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.AuthenticationError as e:
        raise LLMUnavailable(f"Anthropic credentials rejected: {e}") from e
    except TypeError as e:
        # SDK 2.x raises TypeError ("Could not resolve authentication method") when no
        # credentials exist at all (no ANTHROPIC_API_KEY, no `ant auth login` profile).
        # The arguments above are fixed and verified against the SDK, so a TypeError
        # here means missing credentials.
        raise LLMUnavailable(
            f"no Anthropic credentials; set ANTHROPIC_API_KEY in .env ({e})"
        ) from e

    if response.stop_reason == "refusal":
        raise LLMRefusal(f"model declined: {response.stop_details}")
    return "".join(block.text for block in response.content if block.type == "text").strip()
