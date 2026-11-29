"""German number and currency formatting helpers."""

from __future__ import annotations


def fmt_num(value: float, decimals: int = 0) -> str:
    """Format a number with German separators (comma decimal, dot thousands)."""
    if value is None:
        return "–"
    return f"{value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_eur(value: float, decimals: int = 2, vat_label: str = "netto") -> str:
    return f"{fmt_num(value, decimals)} EUR {vat_label}"


def fmt_gb(value: float, decimals: int = 1) -> str:
    return f"{fmt_num(value, decimals)} GB"


def fmt_percent(value: float, decimals: int = 0) -> str:
    return f"{fmt_num(value, decimals)} %"


def fmt_kwh(value: float) -> str:
    return f"{fmt_num(value, 0)} kWh"


def fmt_tps(value: float) -> str:
    if value is None or value == float("inf"):
        return "–"
    return f"{fmt_num(value, 0)} Tokens/s"