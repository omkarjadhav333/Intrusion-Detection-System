"""
config_loader.py
Loads config.yaml and provides typed accessors with sane defaults.
"""
from __future__ import annotations

import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"


def load(path: Path | str | None = None) -> dict:
    """Load and return the YAML config as a plain dict."""
    target = Path(path) if path else _DEFAULT_CONFIG_PATH
    if not target.exists():
        logger.warning("Config not found at %s — using defaults.", target)
        return {}
    try:
        with open(target, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        logger.info("Config loaded from %s", target)
        return cfg
    except yaml.YAMLError as exc:
        logger.error("Config parse error: %s", exc)
        return {}
