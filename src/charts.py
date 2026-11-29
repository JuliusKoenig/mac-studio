"""Plotly chart builders for the dashboard."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

# Consistent palette for resource categories.
RESOURCE_COLORS = {
    "workloads_gb": "#5B8DEF",
    "ai_model_weights_gb": "#7B4FD0",
    "ai_runtime_gb": "#9B6FDC",
    "ai_kv_cache_gb": "#D06FB9",
    "ai_tools_gb": "#E88A5A",
    "ai_vision_gb": "#5FB58F",
    "ai_additional_gb": "#5FC1C8",
    "webodm_gb": "#E0B34A",
}

# Consistent palette for hardware configurations (by id).
HARDWARE_COLORS = {
    "m5max_128_1t": "#3A7CA5",
    "m5max_128_2t": "#56A3CC",
    "m5ultra_96_1t": "#2E8B57",
    "m5ultra_96_2t": "#53B17F",
    "m5ultra_256_1t": "#B0473C",
    "m5ultra_256_2t": "#D96C61",
}


def hardware_color(hw_id: str) -> str:
    return HARDWARE_COLORS.get(hw_id, "#888888")


def _base_layout(title: str = "") -> dict[str, Any]:
    return {
        "title": title,
        "margin": {"l": 40, "r": 20, "t": 50, "b": 40},
        "hoverlabel": {"namelength": -1},
    }


def stacked_ram_chart(rows: list[dict]) -> go.Figure:
    """Rows: list of dicts with 'name' and a 'breakdown' dict of GB values."""
    cats = [r["name"] for r in rows]
    keys = list(RESOURCE_COLORS.keys())
    fig = go.Figure()
    for key in keys:
        values = [r["breakdown"].get(key, 0.0) for r in rows]
        fig.add_trace(
            go.Bar(
                name=key,
                x=cats,
                y=values,
                marker_color=RESOURCE_COLORS[key],
                hovertemplate="%{y:.1f} GB<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_layout(barmode="stack", **_base_layout("RAM-Bedarf nach Ressource (GB)"))
    fig.update_yaxes(title="GB")
    return fig


def webodm_ram_curve(points: list[list[float]], photos: float, ram_at_photos: float) -> go.Figure:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=xs, y=ys, mode="lines+markers", name="Schätzung", line=dict(width=2))
    )
    fig.add_trace(
        go.Scatter(
            x=[photos],
            y=[ram_at_photos],
            mode="markers",
            name="Aktuelle Einstellung",
            marker=dict(size=14, color="red"),
        )
    )
    fig.update_layout(**_base_layout("WebODM RAM-Bedarf nach Bildanzahl"))
    fig.update_yaxes(title="RAM (GB)")
    fig.update_xaxes(title="Bilder pro Projekt")
    return fig


def energy_breakdown_chart(items: list[dict]) -> go.Figure:
    fig = go.Figure()
    for item in items:
        fig.add_trace(
            go.Bar(
                name=item["label"],
                x=[item["kwh"]],
                y=["Verbrauch"],
                orientation="h",
                marker_color=item.get("color", "#5B8DEF"),
                hovertemplate="%{x:.1f} kWh<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_layout(barmode="stack", **_base_layout("Jahresverbrauch nach Zustand (kWh)"))
    return fig


def resale_curves(residual_table: list[list[float]], purchase_netto: float) -> go.Figure:
    years = [r[0] for r in residual_table]
    fig = go.Figure()
    scenarios = [
        ("Pessimistisch", 1, "#B0473C"),
        ("Mittel", 2, "#E0B34A"),
        ("Optimistisch", 3, "#2E8B57"),
    ]
    for label, idx, color in scenarios:
        values = [purchase_netto * r[idx] / 100.0 for r in residual_table]
        fig.add_trace(
            go.Scatter(x=years, y=values, mode="lines+markers", name=label, line=dict(color=color))
        )
    fig.update_layout(**_base_layout("Restwertentwicklung (EUR netto)"))
    fig.update_yaxes(title="EUR netto")
    fig.update_xaxes(title="Jahre", dtick=1)
    return fig


def tco_stacked_chart(rows: list[dict], component_keys: list[tuple[str, str]]) -> go.Figure:
    """rows: list of dicts with 'name' and component float values."""
    cats = [r["name"] for r in rows]
    fig = go.Figure()
    palette = ["#5B8DEF", "#7B4FD0", "#E0B34A", "#2E8B57", "#E88A5A", "#5FC1C8", "#B0473C"]
    for i, (key, label) in enumerate(component_keys):
        values = [r[key] for r in rows]
        fig.add_trace(
            go.Bar(name=label, x=cats, y=values, marker_color=palette[i % len(palette)])
        )
    fig.update_layout(barmode="stack", **_base_layout("Effektive Gesamtkosten nach Komponente (EUR)"))
    fig.update_yaxes(title="EUR netto")
    return fig


def break_even_chart(
    cumulative_cost: list[float],
    cumulative_benefit: list[float],
    labels: list[str],
    breakeven_index: int | None,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=labels, y=cumulative_cost, mode="lines+markers", name="Kumulierte Kosten")
    )
    fig.add_trace(
        go.Scatter(x=labels, y=cumulative_benefit, mode="lines+markers", name="Kumulierter Nutzen")
    )
    if breakeven_index is not None:
        fig.add_hline(y=cumulative_cost[breakeven_index], line_dash="dot", line_color="grey")
        fig.add_vline(x=labels[breakeven_index], line_dash="dot", line_color="grey")
    fig.update_layout(**_base_layout("Break-even: kumulierte Kosten vs. Nutzen"))
    fig.update_yaxes(title="EUR")
    fig.update_xaxes(title="Jahr")
    return fig


def tps_comparison_chart(items: list[dict]) -> go.Figure:
    """items: list of {name, tps_ideal, tps_eff, tps_low}."""
    cats = [i["name"] for i in items]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(name="Theoretisch (100 %)", x=cats, y=[i["tps_ideal"] for i in items])
    )
    fig.add_trace(
        go.Bar(name=f"Effizient (konfiguriert)", x=cats, y=[i["tps_eff"] for i in items])
    )
    fig.update_layout(barmode="group", **_base_layout("Tokens pro Sekunde (theoretisches Modell)"))
    fig.update_yaxes(title="Tokens/s")
    return fig


def strategy_cost_chart(rows: list[dict]) -> go.Figure:
    cats = [r["name"] for r in rows]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=cats,
            y=[r["total_cost"] for r in rows],
            name="Gesamtkosten (5 Jahre)",
            marker_color=[r["color"] for r in rows],
        )
    )
    fig.update_layout(**_base_layout("Strategievergleich: Gesamtkosten über 5 Jahre (EUR)"))
    fig.update_yaxes(title="EUR netto")
    return fig


def tps_output_duration_chart(output_tokens: int, tps_values: dict[str, float]) -> go.Figure:
    labels = list(tps_values.keys())
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=[output_tokens / t if t > 0 else float("inf") for t in tps_values.values()],
            name="Geschätzte Dauer (s)",
            marker_color="#5B8DEF",
        )
    )
    fig.update_layout(**_base_layout(f"Geschätzte Dauer für {output_tokens} Ausgabe-Tokens (s)"))
    fig.update_yaxes(title="Sekunden")
    return fig


def monthly_accumulation(labels: list[str], costs: list[float], benefits: list[float]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=labels, y=costs, mode="lines", name="Kosten"))
    fig.add_trace(go.Scatter(x=labels, y=benefits, mode="lines", name="Nutzen"))
    fig.update_layout(**_base_layout("Kumulierte Kosten und Nutzen über die Zeit (EUR)"))
    fig.update_yaxes(title="EUR")
    return fig