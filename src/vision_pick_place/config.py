"""YAML config loading with attribute access."""

from __future__ import annotations

import os
from types import SimpleNamespace

import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "configs", "default.yaml")


def _to_namespace(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(v) for v in obj]
    return obj


def load_config(path: str | None = None) -> SimpleNamespace:
    """Load a YAML config. Relative paths inside the config resolve against the repo root."""
    with open(path or DEFAULT_CONFIG) as f:
        raw = yaml.safe_load(f)
    cfg = _to_namespace(raw)
    cfg.repo_root = REPO_ROOT
    return cfg


def repo_path(*parts: str) -> str:
    return os.path.join(REPO_ROOT, *parts)
