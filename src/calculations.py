"""Core calculation helpers.

All functions in this module are pure and framework-independent so they can be
unit tested. Decimal GB (10^9) is used for KV cache and image sizes where the
upstream specification uses decimal prefixes; model weights use binary GiB
(2^30) via the conventional ``bits / 8`` bytes formula. Unit choice is
documented per function.
"""

from __future__ import annotations

import math

GIB = 1024**3  # 1 GiB in bytes (kept for reference / possible binary conversions)


# ---------------------------------------------------------------------------
# Money / VAT
# ---------------------------------------------------------------------------

def netto_from_brutto(brutto: float, vat_percent: float) -> float:
    """Convert a gross price to a net price.

    ``netto = brutto / (1 + vat_percent / 100)``.
    """
    if brutto < 0:
        raise ValueError("brutto price must not be negative")
    if vat_percent < 0:
        raise ValueError("vat_percent must not be negative")
    return brutto / (1.0 + vat_percent / 100.0)


def brutto_from_netto(netto: float, vat_percent: float) -> float:
    """Convert a net price to a gross price."""
    if netto < 0:
        raise ValueError("netto price must not be negative")
    if vat_percent < 0:
        raise ValueError("vat_percent must not be negative")
    return netto * (1.0 + vat_percent / 100.0)


def vat_amount(netto: float, vat_percent: float) -> float:
    """Return the VAT amount for a net price."""
    return netto * vat_percent / 100.0


def round_euro(value: float) -> float:
    """Round a monetary value to two decimal places (German EUR convention)."""
    return round(value, 2)


# ---------------------------------------------------------------------------
# Percentages
# ---------------------------------------------------------------------------

def clamp_percent(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, value))


def pct_of(total: float, percent: float) -> float:
    return total * percent / 100.0


# ---------------------------------------------------------------------------
# RAM
# ---------------------------------------------------------------------------

def recommended_ram(total_ram_gb: float, reserve_percent: float) -> float:
    """RAM that keeps the configured safety reserve free.

    ``total / (1 - reserve_percent / 100)``.
    """
    if reserve_percent < 0:
        raise ValueError("reserve_percent must not be negative")
    if reserve_percent >= 100:
        raise ValueError("reserve_percent must be below 100")
    return total_ram_gb / (1.0 - reserve_percent / 100.0)


def reserve_amount(total_ram_gb: float, reserve_percent: float) -> float:
    return pct_of(total_ram_gb, reserve_percent)


def free_ram(hardware_ram_gb: float, total_ram_gb: float) -> float:
    return hardware_ram_gb - total_ram_gb


def utilization_percent(total_ram_gb: float, hardware_ram_gb: float) -> float:
    if hardware_ram_gb <= 0:
        raise ValueError("hardware_ram_gb must be positive")
    return total_ram_gb / hardware_ram_gb * 100.0


# ---------------------------------------------------------------------------
# AI models
# ---------------------------------------------------------------------------

def model_weights_gb(
    parameters_billions: float,
    quantization_bits: float,
    overhead_percent: float,
) -> float:
    """Model weight footprint in decimal GB.

    ``params * bits / 8 * (1 + overhead/100)``. The ``bits/8`` term yields
    bytes; dividing by 1e9 expresses it in decimal GB, matching the reference
    value (27B @ 4 bit = 13.5 GB before overhead). Consistent with the decimal
    GB convention used for KV cache.
    """
    if parameters_billions < 0 or quantization_bits < 0:
        raise ValueError("parameters and quantization must not be negative")
    raw_bytes = parameters_billions * 1e9 * quantization_bits / 8.0
    return raw_bytes / 1e9 * (1.0 + overhead_percent / 100.0)


def kv_cache_gb(
    concurrent_agents: int,
    context_tokens: int,
    kv_cache_kib_per_token: float,
) -> float:
    """KV cache footprint in decimal GB.

    ``agents * tokens * kib/token * 1024 / 1e9``. The ``*1024`` converts the
    per-token KiB figure to bytes; dividing by 1e9 expresses it in decimal GB.
    """
    if concurrent_agents < 0 or context_tokens < 0:
        raise ValueError("agents and context must not be negative")
    bytes_total = (
        concurrent_agents * context_tokens * kv_cache_kib_per_token * 1024
    )
    return bytes_total / 1e9


def agent_tools_gb(concurrent_agents: int, tool_ram_per_agent_gb: float) -> float:
    if concurrent_agents < 0:
        raise ValueError("concurrent_agents must not be negative")
    return concurrent_agents * tool_ram_per_agent_gb


def ai_total_ram_gb(
    model_weights_gb_value: float,
    runtime_gb: float,
    kv_cache_gb_value: float,
    agent_tools_gb_value: float,
    vision_model_gb: float,
    additional_models_gb: float,
    enabled: bool,
) -> float:
    if not enabled:
        return 0.0
    return (
        model_weights_gb_value
        + runtime_gb
        + kv_cache_gb_value
        + agent_tools_gb_value
        + vision_model_gb
        + additional_models_gb
    )


# ---------------------------------------------------------------------------
# WebODM RAM interpolation
# ---------------------------------------------------------------------------

def webodm_ram_interpolate(
    photos: float,
    points: list[list[float]],
) -> float:
    """Linear interpolation of WebODM RAM estimate over the support points.

    Values at or beyond the ends are clamped to the outer support values.
    """
    if photos < 0:
        raise ValueError("photos must not be negative")
    if len(points) < 2:
        raise ValueError("at least two interpolation points required")
    # Sort defensively by x.
    pts = sorted(points, key=lambda p: p[0])
    if photos <= pts[0][0]:
        return float(pts[0][1])
    if photos >= pts[-1][0]:
        return float(pts[-1][1])
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= photos <= x1:
            if x1 == x0:
                return float(y0)
            fraction = (photos - x0) / (x1 - x0)
            return float(y0 + fraction * (y1 - y0))
    return float(pts[-1][1])


def webodm_ram_gb(
    photos_per_project: float,
    complexity_percent: float,
    concurrent_projects: int,
    points: list[list[float]],
    enabled: bool,
) -> float:
    if not enabled:
        return 0.0
    per_project = webodm_ram_interpolate(photos_per_project, points)
    return per_project * complexity_percent / 100.0 * concurrent_projects


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def raw_project_storage_gb(photos_per_project: float, average_image_mb: float) -> float:
    """Raw image data for one project in decimal GB."""
    return photos_per_project * average_image_mb / 1000.0


def total_project_storage_gb(
    raw_project_gb: float,
    stored_projects: int,
    intermediate_factor: float,
) -> float:
    return raw_project_gb * stored_projects * intermediate_factor


# ---------------------------------------------------------------------------
# Energy
# ---------------------------------------------------------------------------

HOURS_PER_YEAR = 8760.0


def energy_annual_kwh(
    workdays: int,
    daily_load_hours: float,
    load_watts: float,
    idle_watts: float,
    always_on: bool,
    extra_watts: float = 0.0,
) -> float:
    """Annual energy consumption in kWh.

    ``load_hours = workdays * daily_load_hours``; when ``always_on`` the
    remaining hours of the year run at idle, otherwise idle hours are zero.
    Extra power (external SSD / NAS) is added to both load and idle.
    """
    if workdays < 0:
        raise ValueError("workdays must not be negative")
    if not (0 <= daily_load_hours <= 24):
        raise ValueError("daily_load_hours must be within 0..24")
    if daily_load_hours * workdays > HOURS_PER_YEAR:
        raise ValueError("load hours exceed total hours in a year")
    load_hours = workdays * daily_load_hours
    idle_hours = (HOURS_PER_YEAR - load_hours) if always_on else 0.0
    load_kw = (load_watts + extra_watts) / 1000.0
    idle_kw = (idle_watts + extra_watts) / 1000.0
    return load_hours * load_kw + idle_hours * idle_kw


def energy_cost(kwh: float, price_per_kwh: float) -> float:
    return kwh * price_per_kwh


# ---------------------------------------------------------------------------
# Resale
# ---------------------------------------------------------------------------

def residual_percent(residual_table: list[list[float]], year: int) -> float:
    """Residual percent for a given year via linear interpolation."""
    if year <= 0:
        return 100.0
    rows = sorted(residual_table, key=lambda r: r[0])
    last_row = rows[-1]
    if year >= last_row[0]:
        # Extrapolate beyond last row by holding the last (pessimistic) value.
        return float(last_row[1])
    for (y0, p0, _m0, _o0), (y1, p1, _m1, _o1) in zip(rows, rows[1:]):
        if y0 <= year <= y1:
            if y1 == y0:
                return float(p0)
            return float(p0 + (p1 - p0) * (year - y0) / (y1 - y0))
    return float(rows[-1][1])


def resale_value(purchase_netto: float, residual_percent_value: float) -> float:
    return purchase_netto * residual_percent_value / 100.0


def depreciation(purchase_netto: float, resale_value_value: float) -> float:
    return purchase_netto - resale_value_value


def monthly_depreciation(depreciation_value: float, years: float) -> float:
    if years <= 0:
        raise ValueError("years must be positive")
    return depreciation_value / (years * 12.0)


def upgrade_payment(future_purchase_netto: float, resale_value_value: float) -> float:
    return future_purchase_netto - resale_value_value


# ---------------------------------------------------------------------------
# TCO
# ---------------------------------------------------------------------------

def tco(
    purchase_netto: float,
    external_hardware_cost: float,
    setup_cost: float,
    annual_energy_cost: float,
    annual_maintenance_cost: float,
    annual_software_cost: float,
    years: float,
    resale_value_value: float,
    external_hardware_residual_value: float,
) -> dict[str, float]:
    initial_investment = purchase_netto + external_hardware_cost + setup_cost
    annual_operating_cost = (
        annual_energy_cost + annual_maintenance_cost + annual_software_cost
    )
    gross_tco = initial_investment + annual_operating_cost * years
    effective_tco = gross_tco - resale_value_value - external_hardware_residual_value
    months = years * 12.0
    monthly_cost = effective_tco / months if months > 0 else 0.0
    return {
        "initial_investment": initial_investment,
        "annual_operating_cost": annual_operating_cost,
        "gross_tco": gross_tco,
        "effective_tco": effective_tco,
        "monthly_cost": monthly_cost,
    }


def monthly_cost_per_employee(
    effective_tco: float,
    years: float,
    employees: int,
) -> float:
    if years <= 0:
        raise ValueError("years must be positive")
    if employees <= 0:
        raise ValueError("employees must be positive")
    return effective_tco / years / 12.0 / employees


# ---------------------------------------------------------------------------
# Economics / payback
# ---------------------------------------------------------------------------

def saved_hours_per_year(
    employees: int,
    saved_minutes_per_day: float,
    workdays: int,
) -> float:
    return employees * saved_minutes_per_day / 60.0 * workdays


def realized_hours(
    saved_hours_per_year_value: float,
    realization_percent: float,
) -> float:
    return saved_hours_per_year_value * realization_percent / 100.0


def annual_benefit(realized_hours_value: float, hourly_cost: float) -> float:
    return realized_hours_value * hourly_cost


def annual_net_benefit(annual_benefit_value: float, annual_operating_cost: float) -> float:
    return annual_benefit_value - annual_operating_cost


def payback_months(initial_investment: float, annual_net_benefit_value: float) -> float | None:
    """Payback in months, or ``None`` when net benefit is not positive."""
    if annual_net_benefit_value <= 0:
        return None
    return initial_investment / annual_net_benefit_value * 12.0


def required_minutes_per_day_for_breakeven(
    annual_operating_cost: float,
    employees: int,
    workdays: int,
    hourly_cost: float,
    realization_percent: float,
) -> float:
    """Daily saved minutes per employee required to cover operating cost.

    Derived from ``annual_benefit == annual_operating_cost``.
    """
    if employees <= 0 or workdays <= 0 or hourly_cost <= 0 or realization_percent <= 0:
        return float("inf")
    required_hours = annual_operating_cost / hourly_cost
    required_realized = required_hours / (realization_percent / 100.0)
    required_minutes_total = required_realized / workdays * 60.0
    return required_minutes_total / employees


# ---------------------------------------------------------------------------
# Generation change / strategy comparison
# ---------------------------------------------------------------------------

def generation_change_costs(
    first_purchase_netto: float,
    first_resale_netto: float,
    second_purchase_netto: float,
    migration_cost: float,
    selling_cost: float,
) -> dict[str, float]:
    """Net cost of switching to a successor device."""
    net_outlay = second_purchase_netto - first_resale_netto
    return {
        "net_outlay": net_outlay,
        "total_switch_cost": net_outlay + migration_cost + selling_cost,
    }