"""Export and import of configuration and results."""

from __future__ import annotations

import csv
import io
import json
from typing import Any


def config_to_json(state: dict) -> str:
    """Serialize the full application state as JSON."""
    return json.dumps(state, indent=2, ensure_ascii=False)


def config_from_json(raw: str) -> dict:
    """Parse and validate an imported JSON configuration."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Ungültige JSON-Datei: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Konfiguration muss ein JSON-Objekt sein.")
    return data


def _rows_to_csv(rows: list[list], header: list) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def hardware_comparison_csv(rows: list[dict]) -> str:
    header = ["Konfiguration", "Brutto EUR", "Netto EUR", "RAM GB", "SSD GB"]
    data = [
        [
            r["name"],
            f"{r['purchase_brutto']:.2f}".replace(".", ","),
            f"{r['purchase_netto']:.2f}".replace(".", ","),
            r["ram_gb"],
            r["ssd_gb"],
        ]
        for r in rows
    ]
    return _rows_to_csv(data, header)


def economics_csv(report: dict) -> str:
    header = ["Kennzahl", "Wert"]
    keys = [
        ("Anschaffung netto EUR", report.get("purchase_netto")),
        ("Jährliche Energiekosten EUR", report.get("annual_energy_cost")),
        ("Jährliche Betriebskosten EUR", report.get("annual_operating_cost")),
        ("Effektive TCO EUR", report.get("effective_tco")),
        ("Monatliche Kosten EUR", report.get("monthly_cost")),
        ("Monatliche Kosten je Mitarbeiter EUR", report.get("monthly_cost_per_employee")),
        ("Jährlicher Nutzen EUR", report.get("annual_benefit")),
        ("Jährlicher Nettonutzen EUR", report.get("annual_net_benefit")),
        ("Amortisation Monate", report.get("payback_months")),
    ]
    data = [[k, f"{v:.2f}".replace(".", ",") if isinstance(v, float) else ("" if v is None else v)]
            for k, v in keys]
    return _rows_to_csv(data, header)


def export_chart_html(fig) -> str:
    """Render a plotly figure to standalone HTML for download."""
    return fig.to_html(include_plotlyjs="cdn", full_html=True)


def assumptions_block(assumptions: dict[str, Any]) -> str:
    """Render all assumptions as JSON for embedding in reports."""
    return json.dumps(assumptions, indent=2, ensure_ascii=False)