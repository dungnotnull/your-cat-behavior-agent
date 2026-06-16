"""
Unified LLM client: Claude (primary) → OpenAI (fallback) → Ollama (offline).
Supports streaming, exponential backoff, cost tracking, PRIVACY_MODE.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Generator, List, Optional

logger = logging.getLogger(__name__)

COST_PER_1K = {
    "claude-opus-4-8":        {"input": 0.015,  "output": 0.075},
    "claude-sonnet-4-6":      {"input": 0.003,  "output": 0.015},
    "claude-haiku-4-5-20251001": {"input": 0.00025, "output": 0.00125},
    "gpt-4o":                 {"input": 0.005,  "output": 0.015},
    "gpt-4o-mini":            {"input": 0.00015,"output": 0.0006},
    "gpt-4-turbo":            {"input": 0.01,   "output": 0.03},
    "llama3":                 {"input": 0.0,    "output": 0.0},
}

DEFAULT_CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-4-8")
DEFAULT_OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o")
DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
MAX_RETRIES = 3


class UnifiedLLMClient:
    def __init__(self, memory_manager=None):
        self._memory = memory_manager
        self._privacy_mode = os.environ.get("PRIVACY_MODE", "false").lower() == "true"

    def _build_provider_chain(self) -> List[str]:
        if self._privacy_mode:
            return ["ollama"]
        chain = []
        if os.environ.get("ANTHROPIC_API_KEY"):
            chain.append("claude")
        if os.environ.get("OPENAI_API_KEY"):
            chain.append("openai")
        chain.append("ollama")
        return chain

    def complete(self, prompt: str, system: str = "", max_tokens: int = 1024) -> Dict[str, Any]:
        chain = self._build_provider_chain()
        last_error = None
        for provider in chain:
            for attempt in range(MAX_RETRIES):
                try:
                    if provider == "claude":
                        return self._call_claude(prompt, system, max_tokens)
                    elif provider == "openai":
                        return self._call_openai(prompt, system, max_tokens)
                    elif provider == "ollama":
                        return self._call_ollama(prompt, system, max_tokens)
                except Exception as e:
                    last_error = e
                    wait = 2 ** attempt
                    logger.warning("[%s] attempt %d failed: %s — retry in %ds", provider, attempt + 1, e, wait)
                    time.sleep(wait)
        raise RuntimeError(f"All LLM providers failed. Last error: {last_error}")

    def stream(self, prompt: str, system: str = "", max_tokens: int = 1024) -> Generator[str, None, None]:
        chain = self._build_provider_chain()
        for provider in chain:
            try:
                yield from self._stream_provider(provider, prompt, system, max_tokens)
                return
            except Exception as e:
                logger.warning("[%s] stream failed: %s", provider, e)
        raise RuntimeError("All LLM providers failed for streaming")

    def _stream_provider(self, provider: str, prompt: str, system: str, max_tokens: int):
        if provider == "claude":
            yield from self._stream_claude(prompt, system, max_tokens)
        elif provider == "openai":
            yield from self._stream_openai(prompt, system, max_tokens)
        elif provider == "ollama":
            yield from self._stream_ollama(prompt, system, max_tokens)

    def _call_claude(self, prompt: str, system: str, max_tokens: int) -> Dict[str, Any]:
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        messages = [{"role": "user", "content": prompt}]
        kwargs = {"model": DEFAULT_CLAUDE_MODEL, "max_tokens": max_tokens, "messages": messages}
        if system:
            kwargs["system"] = system
        response = client.messages.create(**kwargs)
        text = response.content[0].text
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens
        cost = self._calc_cost(DEFAULT_CLAUDE_MODEL, input_tokens, output_tokens)
        self._log_cost("claude", DEFAULT_CLAUDE_MODEL, input_tokens, output_tokens, cost)
        return {"text": text, "provider": "claude", "model": DEFAULT_CLAUDE_MODEL, "cost_usd": cost}

    def _call_openai(self, prompt: str, system: str, max_tokens: int) -> Dict[str, Any]:
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = client.chat.completions.create(
            model=DEFAULT_OPENAI_MODEL, messages=messages, max_tokens=max_tokens
        )
        text = response.choices[0].message.content
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens
        cost = self._calc_cost(DEFAULT_OPENAI_MODEL, input_tokens, output_tokens)
        self._log_cost("openai", DEFAULT_OPENAI_MODEL, input_tokens, output_tokens, cost)
        return {"text": text, "provider": "openai", "model": DEFAULT_OPENAI_MODEL, "cost_usd": cost}

    def _call_ollama(self, prompt: str, system: str, max_tokens: int) -> Dict[str, Any]:
        import urllib.request
        import json as _json
        payload = {
            "model": DEFAULT_OLLAMA_MODEL,
            "prompt": f"{system}\n\n{prompt}" if system else prompt,
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        data = _json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/generate",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = _json.loads(resp.read())
        return {"text": result.get("response", ""), "provider": "ollama", "model": DEFAULT_OLLAMA_MODEL, "cost_usd": 0.0}

    def _stream_claude(self, prompt: str, system: str, max_tokens: int):
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        messages = [{"role": "user", "content": prompt}]
        kwargs = {"model": DEFAULT_CLAUDE_MODEL, "max_tokens": max_tokens, "messages": messages}
        if system:
            kwargs["system"] = system
        with client.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                yield text

    def _stream_openai(self, prompt: str, system: str, max_tokens: int):
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = client.chat.completions.create(
            model=DEFAULT_OPENAI_MODEL, messages=messages, max_tokens=max_tokens, stream=True
        )
        for chunk in response:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    def _stream_ollama(self, prompt: str, system: str, max_tokens: int):
        import urllib.request
        import json as _json
        payload = {
            "model": DEFAULT_OLLAMA_MODEL,
            "prompt": f"{system}\n\n{prompt}" if system else prompt,
            "stream": True,
            "options": {"num_predict": max_tokens},
        }
        data = _json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/generate",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            for line in resp:
                chunk = _json.loads(line)
                token = chunk.get("response", "")
                if token:
                    yield token
                if chunk.get("done"):
                    break

    def _calc_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        rates = COST_PER_1K.get(model, {"input": 0.0, "output": 0.0})
        return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1000.0

    def _log_cost(self, provider: str, model: str, input_tokens: int, output_tokens: int, cost: float) -> None:
        if self._memory:
            try:
                self._memory.log_llm_cost(provider, model, input_tokens, output_tokens, cost, "interpretation")
            except Exception as e:
                logger.debug("LLM cost log failed: %s", e)
