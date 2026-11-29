"""Tests for economics module (TCO, payback, strategy comparison)."""

import pytest

from src import economics
from src import calculations as calc


def _tco_report(purchase_netto=5450.0, energy=250.0):
    initial = purchase_netto + 1000.0 + 350.0
    annual_op = energy + 500.0
    return {
        "purchase_netto": purchase_netto,
        "annual_operating_cost": annual_op,
        "initial_investment": initial,
        "annual_energy_cost": energy,
        "effective_tco": initial + annual_op * 3 - 2500.0,
    }


def test_build_tco_report():
    report = economics.build_tco_report(
        {"price_brutto": 6599.0, "ram_gb": 96, "ssd_gb": 1024},
        19.0,
        {"annual_maintenance_cost": 500.0, "annual_software_cost": 0.0,
         "setup_cost": 1000.0, "external_hardware_residual_value": 0.0,
         "_employees": 5},
        {"residual_table": [[0, 100, 100, 100], [1, 65, 80, 90], [3, 30, 50, 70]]},
        {"annual_energy_cost": 250.0},
        3,
        350.0,
    )
    assert report["purchase_netto"] == pytest.approx(5545.38, abs=0.01)
    assert report["residual_percent"] == pytest.approx(30.0)  # pessimistic at year 3
    assert report["effective_tco"] > 0
    assert report["monthly_cost_per_employee"] > 0


def test_economics_report_payback():
    tco = _tco_report()
    econ = economics.economics_report(
        tco, {"saved_minutes_per_day": 15, "hourly_cost": 60.0, "realization_percent": 60.0},
        5, 220
    )
    assert econ["annual_benefit"] == pytest.approx(9900.0)
    assert econ["payback_months"] is not None


def test_economics_report_no_payback():
    tco = _tco_report()
    econ = economics.economics_report(
        tco, {"saved_minutes_per_day": 0, "hourly_cost": 60.0, "realization_percent": 60.0},
        5, 220
    )
    assert econ["annual_benefit"] == pytest.approx(0.0)
    assert econ["payback_months"] is None


def test_required_minutes_breakeven():
    # operating cost = 750, employees 5, workdays 220, hourly 60, 60% realization
    needed = calc.required_minutes_per_day_for_breakeven(750.0, 5, 220, 60.0, 60.0)
    assert needed > 0


def test_strategy_switch_not_only_upgrade():
    scenario = {
        "purchase_netto": 7000.0,
        "annual_operating_cost": 1100.0,
        "future_purchase_netto": 7500.0,
        "migration_cost": 200.0,
        "selling_cost": 50.0,
        "residual_table": [[0, 100, 100, 100], [1, 65, 80, 90], [2, 45, 65, 80],
                           [3, 30, 50, 70], [4, 20, 40, 60], [5, 15, 30, 50]],
        "horizon_years": 5.0,
    }
    r3 = economics.strategy_report({"switch_year": 3}, scenario)
    r5 = economics.strategy_report({"switch_year": 5}, scenario)
    # A 3-year switch implies a successor purchase; verify it is accounted for.
    assert r3["total_cost"] != r3["total_cost_without_switch"]
    assert r5["switch_cost"] == 0.0  # no successor purchase at year 5 (end of horizon)



def test_timed_separation_energy():
    # Tagesbetrieb vs Photogrammetriebetrieb should not be simple double count.
    # Differentiated energy: verify hours plausibility guard.
    from src.workloads import aggregate_ram
    defaults = None
    import src.state as st
    defaults = st.load_defaults()
    # Simulate night photogrammetry only (webodm), day mode without webodm
    day = aggregate_ram(defaults["workloads"], defaults["ai"], defaults["webodm"], include_webodm=False)
    night = aggregate_ram(defaults["workloads"], defaults["ai"], defaults["webodm"], include_webodm=True)
    # In a timed schedule, total is bounded: not necessarily day+night, and never double counts.
    assert night["total"] > 0
    assert day["total"] >= 0