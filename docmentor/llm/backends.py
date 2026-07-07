"""Backend LLM locali con streaming. Nessuna chiamata esterna: gli unici
endpoint ammessi sono localhost (Ollama o llama.cpp server).

Regola architetturale: al massimo UNA chiamata al modello grande per turno
(la sintesi). Router e verificatore possono usare solo `small_chat` (modello
1-3B) e solo se configurato; altrimenti regole deterministiche.
"""

from __future__ import annotations

import json
from typing import Dict, Iterator, List, Optional
from urllib import request as urlrequest
from urllib.error import URLError
from urllib.parse import urlparse

from ..settings import get_config

Message = Dict[str, str]


def _assert_local(url: str) -> None:
    host = urlparse(url).hostname or ""
    if host not in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        raise RuntimeError(
            f"Backend LLM non locale ({host}): DocMentor è air-gapped, "
            "sono ammessi solo endpoint su localhost."
        )


class BaseBackend:
    name = "base"

    def available(self) -> bool:
        raise NotImplementedError

    def stream_chat(self, messages: List[Message], model: Optional[str] = None,
                    max_tokens: Optional[int] = None) -> Iterator[str]:
        raise NotImplementedError

    def chat(self, messages: List[Message], model: Optional[str] = None,
             max_tokens: Optional[int] = None) -> str:
        return "".join(self.stream_chat(messages, model, max_tokens))

    def warmup(self) -> None:
        try:
            self.chat([{"role": "user", "content": "ok"}], max_tokens=2)
        except Exception:
            pass


class OllamaBackend(BaseBackend):
    name = "ollama"

    def __init__(self):
        cfg = get_config()
        self.url = str(cfg.get("llm.ollama_url", "http://localhost:11434")).rstrip("/")
        _assert_local(self.url)
        self.model = str(cfg.get("llm.model", "llama3.1:8b"))

    def available(self) -> bool:
        try:
            with urlrequest.urlopen(self.url + "/api/tags", timeout=3) as r:
                return r.status == 200
        except (URLError, OSError):
            return False

    def stream_chat(self, messages, model=None, max_tokens=None):
        cfg = get_config()
        options = {
            "temperature": float(cfg.get("llm.temperature", 0.2)),
            "num_predict": int(max_tokens or cfg.get("llm.max_tokens", 1024)),
        }
        if int(cfg.get("llm.num_thread", 0)):
            options["num_thread"] = int(cfg.get("llm.num_thread"))
        if int(cfg.get("llm.num_gpu", -1)) >= 0:
            options["num_gpu"] = int(cfg.get("llm.num_gpu"))
        payload = json.dumps({
            "model": model or self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": str(cfg.get("llm.keep_alive", "30m")),
            "options": options,
        }).encode()
        req = urlrequest.Request(self.url + "/api/chat", data=payload,
                                 headers={"Content-Type": "application/json"})
        with urlrequest.urlopen(req, timeout=600) as resp:
            for line in resp:
                if not line.strip():
                    continue
                data = json.loads(line)
                token = data.get("message", {}).get("content", "")
                if token:
                    yield token
                if data.get("done"):
                    break


class LlamaCppServerBackend(BaseBackend):
    """llama.cpp server con API OpenAI-compatibile (llama-server --api)."""

    name = "llamacpp_server"

    def __init__(self):
        cfg = get_config()
        self.url = str(cfg.get("llm.llamacpp_url", "http://localhost:8080")).rstrip("/")
        _assert_local(self.url)
        self.model = str(cfg.get("llm.model", "local"))

    def available(self) -> bool:
        try:
            with urlrequest.urlopen(self.url + "/health", timeout=3) as r:
                return r.status == 200
        except (URLError, OSError):
            return False

    def stream_chat(self, messages, model=None, max_tokens=None):
        cfg = get_config()
        payload = json.dumps({
            "model": model or self.model,
            "messages": messages,
            "stream": True,
            "temperature": float(cfg.get("llm.temperature", 0.2)),
            "max_tokens": int(max_tokens or cfg.get("llm.max_tokens", 1024)),
        }).encode()
        req = urlrequest.Request(self.url + "/v1/chat/completions", data=payload,
                                 headers={"Content-Type": "application/json"})
        with urlrequest.urlopen(req, timeout=600) as resp:
            for line in resp:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                delta = json.loads(chunk)["choices"][0].get("delta", {})
                token = delta.get("content", "")
                if token:
                    yield token


class ExtractiveBackend(BaseBackend):
    """Fallback senza LLM: il sintetizzatore compone la risposta in modo
    deterministico dagli estratti dei manuali. Sempre disponibile: la
    piattaforma non si ferma mai per l'assenza del modello."""

    name = "extractive"

    def available(self) -> bool:
        return True

    def stream_chat(self, messages, model=None, max_tokens=None):
        return iter(())


_backend: Optional[BaseBackend] = None


def get_backend(refresh: bool = False) -> BaseBackend:
    global _backend
    if _backend is not None and not refresh:
        return _backend
    preferred = str(get_config().get("llm.backend", "ollama"))
    order: List[BaseBackend] = []
    if preferred == "llamacpp_server":
        order = [LlamaCppServerBackend(), OllamaBackend()]
    elif preferred == "extractive":
        order = []
    else:
        order = [OllamaBackend(), LlamaCppServerBackend()]
    for b in order:
        if b.available():
            _backend = b
            return b
    _backend = ExtractiveBackend()
    return _backend


def small_chat(messages: List[Message], max_tokens: int = 128) -> Optional[str]:
    """Chiamata al modello PICCOLO (router/verificatore). None se non
    configurato: chi chiama deve avere un percorso deterministico."""
    small = str(get_config().get("llm.small_model", "") or "")
    if not small:
        return None
    backend = get_backend()
    if isinstance(backend, ExtractiveBackend):
        return None
    try:
        return backend.chat(messages, model=small, max_tokens=max_tokens)
    except Exception:
        return None
