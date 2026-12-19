"""Tiny adapters that turn a model into a function  call_llm(prompt) -> str.

NOT TESTED in the development sandbox (no network there). Try each once on your machine.
  ollama_client('llama3.2')              - a local model, free and private (needs Ollama running)
  anthropic_client()                     - needs `pip install anthropic` and ANTHROPIC_API_KEY
"""
from __future__ import annotations

import json
import os
import urllib.request


def ollama_client(model: str, host: str = "http://localhost:11434"):
    def call(prompt: str) -> str:
        body = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
        req = urllib.request.Request(f"{host}/api/generate", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["response"]
    return call


def anthropic_client(model: str | None = None, max_tokens: int = 500):
    import anthropic
    client = anthropic.Anthropic()
    name = model or os.environ.get("EMAIL_AGENT_MODEL", "claude-haiku-5-5")

    def call(prompt: str) -> str:
        msg = client.messages.create(model=name, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text
    return call


def from_spec(spec: str | None):
    """'ollama:llama3.2' or 'anthropic' or 'anthropic:model-name' -> call_llm, or None."""
    if not spec:
        return None
    kind, _, name = spec.partition(":")
    if kind == "ollama":
        return ollama_client(name or "llama3.2")
    if kind == "anthropic":
        return anthropic_client(name or None)
    raise ValueError("use --llm ollama:<model> or --llm anthropic[:<model>]")
