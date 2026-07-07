"""Backend LLM locali — nessuna chiamata a servizi esterni.

Sono supportati due motori "tipo llama", entrambi eseguiti sulla macchina
dell'operatore:

* **Ollama** (default): server locale su ``http://localhost:11434``.
  Installazione: https://ollama.com — poi ``ollama pull llama3.1:8b``.
* **llama-cpp-python**: carica direttamente un modello GGUF dal disco.

Se nessun motore è disponibile, il chatbot funziona comunque in modalità
"solo estrazione": restituisce le sezioni pertinenti dei manuali senza
rielaborarle (utile per verifiche e per ambienti senza GPU).
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional
from urllib import request as urlrequest
from urllib.error import URLError

from . import config

Message = Dict[str, str]  # {"role": "system"|"user"|"assistant", "content": str}


class LLMError(RuntimeError):
    pass


class BaseBackend:
    name = "base"

    def available(self) -> bool:
        raise NotImplementedError

    def chat(self, messages: List[Message]) -> str:
        raise NotImplementedError


class OllamaBackend(BaseBackend):
    """Parla con il server Ollama locale (localhost, nessuna API esterna)."""

    name = "ollama"

    def __init__(self, url: str = "", model: str = ""):
        self.url = (url or config.OLLAMA_URL).rstrip("/")
        self.model = model or config.OLLAMA_MODEL

    def available(self) -> bool:
        try:
            with urlrequest.urlopen(self.url + "/api/tags", timeout=3) as resp:
                return resp.status == 200
        except (URLError, OSError):
            return False

    def chat(self, messages: List[Message]) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": config.LLM_TEMPERATURE,
                    "num_predict": config.LLM_MAX_TOKENS,
                },
            }
        ).encode("utf-8")
        req = urlrequest.Request(
            self.url + "/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlrequest.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (URLError, OSError) as e:
            raise LLMError(f"Errore di comunicazione con Ollama: {e}") from e
        return data.get("message", {}).get("content", "").strip()


class LlamaCppBackend(BaseBackend):
    """Esegue un modello GGUF locale tramite llama-cpp-python."""

    name = "llamacpp"

    def __init__(self, model_path: str = ""):
        self.model_path = model_path or config.LLAMACPP_MODEL_PATH
        self._llm = None

    def available(self) -> bool:
        if not self.model_path:
            return False
        try:
            import llama_cpp  # noqa: F401
        except ImportError:
            return False
        from pathlib import Path

        return Path(self.model_path).exists()

    def _load(self):
        if self._llm is None:
            from llama_cpp import Llama

            self._llm = Llama(
                model_path=self.model_path,
                n_ctx=config.LLAMACPP_CTX,
                verbose=False,
            )
        return self._llm

    def chat(self, messages: List[Message]) -> str:
        llm = self._load()
        out = llm.create_chat_completion(
            messages=messages,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )
        return out["choices"][0]["message"]["content"].strip()


class ExtractiveBackend(BaseBackend):
    """Fallback senza LLM: non genera testo, il motore RAG mostrerà
    direttamente gli estratti dei manuali. Sempre disponibile."""

    name = "estrattivo"

    def available(self) -> bool:
        return True

    def chat(self, messages: List[Message]) -> str:
        return ""


def get_backend(preferred: Optional[str] = None) -> BaseBackend:
    """Sceglie il primo backend locale disponibile."""
    preferred = preferred or config.LLM_BACKEND
    candidates: List[BaseBackend] = []
    if preferred == "llamacpp":
        candidates = [LlamaCppBackend(), OllamaBackend()]
    else:
        candidates = [OllamaBackend(), LlamaCppBackend()]
    for backend in candidates:
        if backend.available():
            return backend
    return ExtractiveBackend()
