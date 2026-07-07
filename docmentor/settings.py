"""Caricamento della configurazione (config/*.yaml) con default sicuri.

La configurazione è un albero di dizionari accessibile con notazione a
punti: ``cfg.get("llm.model")``. La directory di configurazione può essere
sovrascritta con la variabile d'ambiente DOCMENTOR_CONFIG_DIR (usata dai
test per lavorare su corpora fittizi).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
DEFAULT_CONFIG_DIR = PACKAGE_DIR / "config"


class Config:
    def __init__(self, data: dict, config_dir: Path):
        self._data = data
        self.config_dir = config_dir

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for key in dotted.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    # -- percorsi risolti rispetto alla radice del repository -------------
    def path(self, dotted: str, default: str = "") -> Path:
        raw = str(self.get(dotted, default))
        p = Path(raw)
        return p if p.is_absolute() else REPO_ROOT / p

    @property
    def storage_dir(self) -> Path:
        d = self.path("paths.storage_dir", "docmentor/storage")
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def db_path(self) -> Path:
        return self.storage_dir / "docmentor.db"


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def config_dir() -> Path:
    return Path(os.environ.get("DOCMENTOR_CONFIG_DIR", DEFAULT_CONFIG_DIR))


@lru_cache(maxsize=None)
def _load(config_dir_str: str) -> Config:
    cdir = Path(config_dir_str)
    return Config(_load_yaml(cdir / "config.yaml"), cdir)


def get_config() -> Config:
    return _load(str(config_dir()))


def get_sources() -> list[dict]:
    return _load_yaml(config_dir() / "sources.yaml").get("sources", [])


@lru_cache(maxsize=None)
def _infocode_map(config_dir_str: str) -> dict:
    return _load_yaml(Path(config_dir_str) / "infocode_map.yaml")


def get_infocode_map() -> dict:
    return _infocode_map(str(config_dir()))


@lru_cache(maxsize=None)
def _synonyms(config_dir_str: str) -> list[list[str]]:
    data = _load_yaml(Path(config_dir_str) / "synonyms.yaml")
    return [[str(w) for w in group] for group in data.get("groups", [])]


def get_synonym_groups() -> list[list[str]]:
    return _synonyms(str(config_dir()))


def reset_caches() -> None:
    """Per i test: ricarica la configurazione al prossimo accesso."""
    _load.cache_clear()
    _infocode_map.cache_clear()
    _synonyms.cache_clear()
