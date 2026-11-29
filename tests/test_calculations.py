"""Tests for core calculations and economics."""

import pytest

from src import calculations as calc
from src import economics
from src import state as state_mod
from src import workloads as wl_mod
from src import hardware as hw_mod


# ---------------------------------------------------------------------------
# Netto / Brutto
# ---------------------------------------------------------------------------

def test_netto_from_brutto_reference():
    assert round(calc.netto_from_brutto(6599.0, 19.0), 2) == 5545.38


def test_netto_ssd_upgrade():
    assert round(calc.netto_from_brutto(550.0, 19.0), 2) == 462.18


def test_brutto_roundtrip():
    net = calc.netto_from_brutto(6189.0, 19.0)
    assert round(calc.brutto_from_netto(net, 19.0), 2) == 6189.0


def test_netto_negative_rejected():
    with pytest.raises(ValueError):
        calc.netto_from_brutto(-1.0, 19.0)


# ---------------------------------------------------------------------------
# RAM
# ---------------------------------------------------------------------------

def test_recommended_ram_reserve():
    # 100 GB total, 15% reserve -> 100 / 0.85
    assert round(calc.recommended_ram(100.0, 15.0), 2) == pytest.approx(117.65, abs=0.01)


def test_utilization():
    assert calc.utilization_percent(64.0, 128.0) == pytest.approx(50.0)


def test_reserve_reject_100():
    with pytest.raises(ValueError):
        calc.recommended_ram(100.0, 100.0)


# ---------------------------------------------------------------------------
# AI models / KV cache
# ---------------------------------------------------------------------------

def test_model_weights_27b_4bit():
    # 13.5 GiB before overhead
    w = calc.model_weights_gb(27, 4, 0)
    assert w == pytest.approx(13.5, abs=0.01)


def test_model_weights_with_overhead():
    w = calc.model_weights_gb(27, 4, 12)
    assert w == pytest.approx(13.5 * 1.12, abs=0.01)


def test_kv_cache_gb():
    # 3 agents * 32768 tokens * 128 KiB * 1024 / 1e9
    expected = 3 * 32768 * 128 * 1024 / 1e9
    assert calc.kv_cache_gb(3, 32768, 128) == pytest.approx(expected)


def test_ai_total_ram():
    total = calc.ai_total_ram_gb(10, 3, 2, 6, 8, 0, enabled=True)
    assert total == pytest.approx(29.0)


def test_ai_disabled_returns_zero():
    assert calc.ai_total_ram_gb(10, 3, 2, 6, 8, 0, enabled=False) == 0.0


# ---------------------------------------------------------------------------
# WebODM
# ---------------------------------------------------------------------------

POINTS = [[0, 0], [40, 4], [250, 16], [500, 32], [1500, 64], [2500, 128], [3500, 192], [5000, 256]]


def test_webodm_interpolate_500():
    assert round(calc.webodm_ram_interpolate(500, POINTS), 1) == pytest.approx(32.0)


def test_webodm_interpolate_linear_mid():
    # between 40 (4) and 250 (16): at 145 -> 4 + (145-40)/(210)*12
    expected = 4 + (145 - 40) / (250 - 40) * 12
    assert round(calc.webodm_ram_interpolate(145, POINTS), 4) == pytest.approx(expected)


def test_webodm_clamp_zero():
    assert calc.webodm_ram_interpolate(0, POINTS) == 0


def test_webodm_clamp_max():
    assert calc.webodm_ram_interpolate(6000, POINTS) == 256


def test_raw_project_storage_500x25():
    assert round(calc.raw_project_storage_gb(500, 25), 1) == pytest.approx(12.5)


# ---------------------------------------------------------------------------
# Energy
# ---------------------------------------------------------------------------

def test_energy_annual_kwh_reference():
    kwh = calc.energy_annual_kwh(220, 8, 150, 15, always_on=True)
    assert round(kwh, 1) == pytest.approx(369.0, abs=0.5)


def test_energy_always_on_idle():
    # 220*8 load hours; remaining year hours idle at 15W
    load_hours = 220 * 8
    idle_hours = 8760 - load_hours
    expected = load_hours * 150 / 1000 + idle_hours * 15 / 1000
    assert calc.energy_annual_kwh(220, 8, 150, 15, True) == pytest.approx(expected)


def test_energy_not_always_on_has_no_idle():
    kwh = calc.energy_annual_kwh(220, 8, 150, 15, always_on=False)
    assert kwh == pytest.approx(220 * 8 * 150 / 1000)


def test_energy_invalid_hours():
    with pytest.raises(ValueError):
        calc.energy_annual_kwh(365, 25, 150, 15, True)
    with pytest.raises(ValueError):
        calc.energy_annual_kwh(366, 24, 150, 15, True)


# ---------------------------------------------------------------------------
# Resale
# ---------------------------------------------------------------------------

def test_resale_value():
    assert calc.resale_value(5000.0, 50.0) == pytest.approx(2500.0)


def test_residual_percent_at_points():
    table = [[0, 100, 100, 100], [1, 65, 80, 90], [3, 30, 50, 70]]
    assert calc.residual_percent(table, 1) == pytest.approx(65.0)
    assert calc.residual_percent(table, 3) == pytest.approx(30.0)


def test_residual_interpolation():
    table = [[0, 100, 100, 100], [2, 45, 65, 80]]
    # at year 1: 100 + (45-100)*(1)/(2) = 72.5 (pessimistic)
    assert calc.residual_percent(table, 1) == pytest.approx(72.5)


def test_upgrade_payment():
    assert calc.upgrade_payment(7500.0, 2500.0) == pytest.approx(5000.0)


def test_monthly_depreciation():
    assert calc.monthly_depreciation(3600.0, 3) == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# TCO
# ---------------------------------------------------------------------------

def test_tco_components():
    r = calc.tco(5000, 500, 1000, 600, 500, 0, 3, 2500, 0)
    assert r["initial_investment"] == pytest.approx(6500.0)
    assert r["annual_operating_cost"] == pytest.approx(1100.0)
    assert r["gross_tco"] == pytest.approx(6500 + 1100 * 3)
    assert r["effective_tco"] == pytest.approx(6500 + 3300 - 2500)


def test_monthly_cost_per_employee():
    assert round(calc.monthly_cost_per_employee(7300.0, 3, 5), 2) == pytest.approx(40.56, abs=0.01)


# ---------------------------------------------------------------------------
# Economics / payback
# ---------------------------------------------------------------------------

def test_saved_hours_reference():
    saved = calc.saved_hours_per_year(5, 15, 220)
    assert saved == pytest.approx(275.0)


def test_realized_and_benefit():
    saved = calc.saved_hours_per_year(5, 15, 220)
    realized = calc.realized_hours(saved, 60)
    benefit = calc.annual_benefit(realized, 60)
    assert round(benefit) == pytest.approx(9900.0)


def test_payback_none_when_negative():
    assert calc.payback_months(6500, -100) is None


def test_payback_positive():
    assert round(calc.payback_months(6500, 100), 2) == pytest.approx(12 * 65.0, abs=0.1)


# ---------------------------------------------------------------------------
# Generation change
# ---------------------------------------------------------------------------

def test_generation_change():
    r = calc.generation_change_costs(7000, 3500, 7500, 200, 50)
    assert r["net_outlay"] == pytest.approx(4000.0)
    assert r["total_switch_cost"] == pytest.approx(4250.0)


def test_strategy_report():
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
    r = economics.strategy_report({"switch_year": 3}, scenario)
    assert r["horizon"] == 5
    assert r["switch_year"] == 3
    assert r["total_cost"] > 0
    assert r["total_cost_without_switch"] > 0


# ---------------------------------------------------------------------------
# Aggregates / state
# ---------------------------------------------------------------------------

def test_aggregate_ram_no_double_count():
    defaults = state_mod.load_defaults()
    agg = wl_mod.aggregate_ram(defaults["workloads"], defaults["ai"], defaults["webodm"])
    # webodm separate, not inside docker
    assert "webodm_gb" in agg["breakdown"]
    assert agg["total"] == sum(agg["breakdown"].values())


def test_apply_scenario_changes_workloads():
    defaults = state_mod.load_defaults()
    scenarios = state_mod.load_scenarios()
    s1 = next(s for s in scenarios if s["id"] == "s1_ki_server")
    new_state = state_mod.apply_scenario(defaults, s1)
    wl = {w["key"]: w for w in new_state["workloads"]}
    assert wl["vectorworks"]["active"] is False
    assert wl["postgres"]["active"] is True


def test_hardware_validation():
    hw = hw_mod.load_hardware()
    errors = hw_mod.validate_hardware(hw)
    assert errors == []
    assert len(hw) == 6


def test_netto_prices_from_config():
    hw = hw_mod.load_hardware()
    net = hw_mod.netto_price(hw[3], 19.0)  # m5ultra_96_2t 7149
    assert round(net, 2) == pytest.approx(6007.56, abs=0.01)