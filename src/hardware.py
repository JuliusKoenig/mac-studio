"""Hardware configuration loading and helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import calculations as calc

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
HARDWARE_FILE = DEFAULT_CONFIG_DIR / "hardware.json"


def load_hardware(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load the hardware list from the JSON config."""
    p = Path(path) if path else HARDWARE_FILE
    if not p.exists():
        raise FileNotFoundError(f"hardware config not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    return data["hardware"]


def load_hardware_defaults(path: Path | str | None = None) -> dict[str, Any]:
    """Load the full hardware config file (including shared notes)."""
    p = Path(path) if path else HARDWARE_FILE
    return json.loads(p.read_text(encoding="utf-8"))


def netto_price(hw: dict[str, Any], vat_percent: float) -> float:
    """Net price of a hardware configuration."""
    return calc.netto_from_brutto(float(hw["price_brutto"]), vat_percent)


def hardware_by_id(hardware: list[dict[str, Any]], hw_id: str) -> dict[str, Any] | None:
    for hw in hardware:
        if hw["id"] == hw_id:
            return hw
    return None


def family_of(hw: dict[str, Any]) -> str:
    """Return a coarse family key (max/ultra) for colouring."""
    if hw["cpu_cores"] >= 30:
        return "ultra"
    return "max"


def validate_hardware(hardware: list[dict[str, Any]]) -> list[str]:
    """Basic structural validation of the hardware list. Returns errors."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    for hw in hardware:
        hw_id = hw.get("id")
        if not hw_id:
            errors.append("hardware entry missing 'id'")
            continue
        if hw_id in seen_ids:
            errors.append(f"duplicate hardware id '{hw_id}'")
        seen_ids.add(hw_id)
        for field in ("ram_gb", "ssd_gb", "price_brutto", "cpu_cores", "gpu_cores"):
            if hw.get(field) is None:
                errors.append(f"hardware '{hw_id}' missing field '{field}'")
        if float(hw.get("ram_gb", 0)) <= 0:
            errors.append(f"hardware '{hw_id}' has non-positive RAM")
        if float(hw.get("price_brutto", 0)) < 0:
            errors.append(f"hardware '{hw_id}' has negative price")
    return errors