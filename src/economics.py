"""Economics: TCO, resale, payback and strategy comparison."""

from __future__ import annotations

from . import calculations as calc


def build_tco_report(
    hw: dict,
    vat_percent: float,
    tco_cfg: dict,
    resale_cfg: dict,
    energy_report: dict,
    years: float,
    external_hardware_cost: float,
) -> dict:
    """Compute a full TCO report for a single hardware configuration."""
    purchase_netto = calc.netto_from_brutto(float(hw["price_brutto"]), vat_percent)
    annual_energy_cost = energy_report["annual_energy_cost"]

    annual_maintenance = float(tco_cfg.get("annual_maintenance_cost", 0.0))
    annual_software = float(tco_cfg.get("annual_software_cost", 0.0))
    setup_cost = float(tco_cfg.get("setup_cost", 0.0))
    ext_residual = float(tco_cfg.get("external_hardware_residual_value", 0.0))

    residual_pct = calc.residual_percent(resale_cfg["residual_table"], int(years))
    resale_netto = calc.resale_value(purchase_netto, residual_pct)

    tco = calc.tco(
        purchase_netto,
        external_hardware_cost,
        setup_cost,
        annual_energy_cost,
        annual_maintenance,
        annual_software,
        years,
        resale_netto,
        ext_residual,
    )
    monthly_per_employee = calc.monthly_cost_per_employee(
        tco["effective_tco"], years, int(tco_cfg.get("_employees", 5))
    )
    return {
        "purchase_netto": purchase_netto,
        "purchase_brutto": float(hw["price_brutto"]),
        "annual_energy_cost": annual_energy_cost,
        "annual_maintenance": annual_maintenance,
        "annual_software": annual_software,
        "setup_cost": setup_cost,
        "external_hardware_cost": external_hardware_cost,
        "external_hardware_residual_value": ext_residual,
        "residual_percent": residual_pct,
        "resale_netto": resale_netto,
        "depreciation": calc.depreciation(purchase_netto, resale_netto),
        "monthly_depreciation": calc.monthly_depreciation(
            calc.depreciation(purchase_netto, resale_netto), years
        ),
        "gross_tco": tco["gross_tco"],
        "effective_tco": tco["effective_tco"],
        "monthly_cost": tco["monthly_cost"],
        "monthly_cost_per_employee": monthly_per_employee,
        "initial_investment": tco["initial_investment"],
        "annual_operating_cost": tco["annual_operating_cost"],
    }


def economics_report(
    tco_report: dict,
    econ_cfg: dict,
    employees: int,
    workdays: int,
) -> dict:
    annual_op = tco_report["annual_operating_cost"]
    saved = calc.saved_hours_per_year(
        employees, float(econ_cfg["saved_minutes_per_day"]), workdays
    )
    realized = calc.realized_hours(saved, float(econ_cfg["realization_percent"]))
    benefit = calc.annual_benefit(realized, float(econ_cfg["hourly_cost"]))
    net_benefit = calc.annual_net_benefit(benefit, annual_op)
    payback = calc.payback_months(tco_report["initial_investment"], net_benefit)
    required_min = calc.required_minutes_per_day_for_breakeven(
        annual_op,
        employees,
        workdays,
        float(econ_cfg["hourly_cost"]),
        float(econ_cfg["realization_percent"]),
    )
    years = tco_report.get("_years", 3.0)
    total_benefit = benefit * years
    net_vs_tco = total_benefit - tco_report["effective_tco"]
    benefit_per_employee = benefit / employees if employees else 0.0
    return {
        "saved_hours": saved,
        "realized_hours": realized,
        "annual_benefit": benefit,
        "annual_net_benefit": net_benefit,
        "payback_months": payback,
        "required_minutes_for_breakeven": required_min,
        "total_benefit": total_benefit,
        "net_vs_tco": net_vs_tco,
        "benefit_per_employee": benefit_per_employee,
    }


def strategy_report(strategy: dict, scenario: dict) -> dict:
    """Compute total costs over the strategy horizon including generation change.

    ``scenario`` must contain: purchase_netto, energy, maintenance, software,
    residual table, horizon years, future purchase, migration, selling.
    """
    horizon = float(scenario["horizon_years"])
    first = float(scenario["purchase_netto"])
    switch_year = float(strategy["switch_year"])
    annual_op = float(scenario["annual_operating_cost"])
    future = float(scenario["future_purchase_netto"])
    migration = float(scenario["migration_cost"])
    selling = float(scenario["selling_cost"])
    residual_table = scenario["residual_table"]

    total_without_switch = first + annual_op * horizon - calc.resale_value(
        first, calc.residual_percent(residual_table, int(round(horizon)))
    )

    # A switch only happens when the successor is bought before the horizon ends.
    if switch_year >= horizon or switch_year <= 0:
        return {
            "horizon": horizon,
            "switch_year": switch_year,
            "first_resale": 0.0,
            "first_operating": 0.0,
            "second_purchase": 0.0,
            "second_resale": 0.0,
            "second_operating": 0.0,
            "switch_cost": 0.0,
            "net_outlay": 0.0,
            "total_cost": total_without_switch,
            "total_cost_without_switch": total_without_switch,
        }

    # Costs of first device over its holding period.
    first_resale_pct = calc.residual_percent(residual_table, int(round(switch_year)))
    first_resale = calc.resale_value(first, first_resale_pct)
    first_operating = annual_op * switch_year

    # Successor device from switch to end of horizon.
    remaining = horizon - switch_year
    second_purchase = future
    second_resale_pct = calc.residual_percent(residual_table, int(round(remaining)))
    second_resale = calc.resale_value(second_purchase, second_resale_pct)
    second_operating = annual_op * remaining

    switch = calc.generation_change_costs(
        first, first_resale, second_purchase, migration, selling
    )

    total_cost = (
        first
        + first_operating
        + switch["net_outlay"]
        + migration
        + selling
        + second_operating
        - second_resale
    )

    return {
        "horizon": horizon,
        "switch_year": switch_year,
        "first_resale": first_resale,
        "first_operating": first_operating,
        "second_purchase": second_purchase,
        "second_resale": second_resale,
        "second_operating": second_operating,
        "switch_cost": switch["total_switch_cost"],
        "net_outlay": switch["net_outlay"],
        "total_cost": total_cost,
        "total_cost_without_switch": total_without_switch,
    }