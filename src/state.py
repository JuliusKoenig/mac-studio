"""Application state management and JSON scenario handling."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
DEFAULTS_FILE = DEFAULT_CONFIG_DIR / "defaults.json"
SCENARIOS_FILE = DEFAULT_CONFIG_DIR / "scenarios.json"


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_defaults(path: Path | str | None = None) -> dict:
    return _load_json(Path(path) if path else DEFAULTS_FILE)


def load_scenarios(path: Path | str | None = None) -> list[dict]:
    data = _load_json(Path(path) if path else SCENARIOS_FILE)
    return data["scenarios"]


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into a deep copy of base."""
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def apply_scenario(state: dict, scenario: dict) -> dict:
    """Apply a scenario's overrides to the current state.

    Workloads are matched by key; AI and WebODM overrides are merged in place.
    """
    result = deepcopy(state)
    for wl in result.get("workloads", []):
        if wl["key"] in scenario.get("workloads", {}):
            over = scenario["workloads"][wl["key"]]
            if "active" in over:
                wl["active"] = over["active"]
            if "ram_gb" in over:
                wl["ram_gb"] = over["ram_gb"]
    result["ai"] = deep_merge(result["ai"], scenario.get("ai", {}))
    result["webodm"] = deep_merge(result["webodm"], scenario.get("webodm", {}))
    return result


def fresh_state(defaults: dict) -> dict:
    return deepcopy(defaults)