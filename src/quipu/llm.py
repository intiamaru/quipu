"""LLM backends for extraction and answering. Anything with `.complete(prompt, system)` works."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from typing import Protocol

import httpx


class LLM(Protocol):
    def complete(self, prompt: str, system: str = "", max_tokens: int = 4096) -> str: ...


def _retry(fn, attempts: int = 4):
    for i in range(attempts):
        try:
            return fn()
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(2 ** i)


class AnthropicLLM:
    def __init__(self, model: str = "claude-haiku-5-5", api_key: str | None = None,
                 temperature: float = 0.0):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.temperature = temperature
        self.http = httpx.Client(timeout=300)

    def complete(self, prompt, system="", max_tokens=4096):
        def call():
            body = {"model": self.model, "max_tokens": max_tokens, "temperature": self.temperature,
                    "messages": [{"role": "user", "content": prompt}]}
            if system:
                body["system"] = system
            r = self.http.post("https://api.anthropic.com/v1/messages", json=body, headers={
                "x-api-key": self.api_key, "anthropic-version": "2023-06-01"})
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"])
        return _retry(call)


class OpenAILLM:
    """OpenAI-compatible chat completions (OpenAI, Azure, Ollama, vLLM, OpenRouter, LiteLLM...)."""

    def __init__(self, model: str = "gpt-4o-mini", base_url: str | None = None,
                 api_key: str | None = None, temperature: float = 0.0):
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.temperature = temperature
        self.http = httpx.Client(timeout=300)

    def complete(self, prompt, system="", max_tokens=4096):
        def call():
            msgs = ([{"role": "system", "content": system}] if system else []) + [
                {"role": "user", "content": prompt}]
            r = self.http.post(f"{self.base_url}/chat/completions", json={
                "model": self.model, "messages": msgs, "temperature": self.temperature,
                "max_tokens": max_tokens}, headers={"Authorization": f"Bearer {self.api_key}"})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        return _retry(call)


class ClaudeCodeLLM:
    """Uses a local, logged-in `claude` CLI in headless mode. Handy for development."""

    def __init__(self, model: str = "haiku", timeout: int = 300, lean: bool = True):
        self.model = model
        self.timeout = timeout
        self.lean = lean  # skip the user's MCP servers, hooks and settings: faster, no side effects

    def complete(self, prompt, system="", max_tokens=4096):
        text = (system + "\n\n" + prompt) if system else prompt

        def call():
            cmd = ["claude", "-p", "--model", self.model, "--output-format", "text",
                   "--disallowedTools", "Bash,Edit,Write,Read,WebFetch,WebSearch,Glob,Grep,Task"]
            if self.lean:
                cmd += ["--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
                        "--setting-sources", ""]
            p = subprocess.run(cmd, input=text, capture_output=True, text=True,
                               timeout=self.timeout, cwd=tempfile.gettempdir())
            if p.returncode != 0 or not p.stdout.strip():
                raise RuntimeError(f"claude CLI failed: {p.stderr[-500:]}")
            return p.stdout
        return _retry(call)


def parse_json(text: str):
    """Pull the first JSON object/array out of an LLM reply (handles ``` fences and prose)."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("no JSON in reply")
    dec = json.JSONDecoder()
    obj, _ = dec.raw_decode(text[start:])
    return obj
