"""Carga de configuración (config.yaml) y secretos (.env)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def _to_ns(obj):
    """Convierte dicts anidados en SimpleNamespace para acceso cómodo: cfg.asr.model."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_ns(v) for v in obj]
    return obj


def load_config(path=None) -> SimpleNamespace:
    """Lee config.yaml y carga el .env (HF_TOKEN, etc.) si existe."""
    import os
    load_dotenv(ROOT / ".env")
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    cfg = _to_ns(data)
    cfg.root = ROOT
    return cfg


def resolve_path(rel) -> Path:
    """Resuelve una ruta relativa respecto a la raíz del proyecto."""
    p = Path(rel)
    return p if p.is_absolute() else (ROOT / p)


def get_path(cfg, dotted: str) -> Path:
    """Ruta absoluta declarada en config.yaml bajo `paths.<dotted>`.

    Admite claves anidadas: get_path(cfg, "sedipualba.manuales").
    """
    node = cfg.paths
    for part in dotted.split("."):
        node = getattr(node, part)
    return resolve_path(node)
