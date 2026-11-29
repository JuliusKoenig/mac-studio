"""Mac Studio Engineering & AI Evaluation – Streamlit application.

Start with: ``streamlit run app.py``
"""

from __future__ import annotations

import json
from copy import deepcopy

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import calculations as calc
from src import charts, economics, export, format as fmt, hardware as hw_mod
from src import state as state_mod
from src import workloads as wl_mod

st.set_page_config(page_title="Mac Studio Evaluation", layout="wide")

st.session_state.setdefault("page_loaded", False)


def get_state() -> dict:
    if "state" not in st.session_state:
        st.session_state["state"] = state_mod.fresh_state(state_mod.load_defaults())
        st.session_state["state"]["hardware"] = hw_mod.load_hardware()
        st.session_state["state"]["scenarios"] = state_mod.load_scenarios()
        st.session_state["state"]["selected_hardware_id"] = "m5ultra_96_1t"
    return st.session_state["state"]


STATE = get_state()
HW = STATE["hardware"]
SCENARIOS = STATE["scenarios"]
G = STATE["globals"]
AI = STATE["ai"]
WEBODM = STATE["webodm"]
STORAGE = STATE["storage"]
ENERGY = STATE["energy"]
RESALE = STATE["resale"]
TCO_CFG = STATE["tco"]
ECON = STATE["economics"]
STRAT = STATE["strategies"]
PERF = STATE["performance"]


# ---------------------------------------------------------------------------
# Derived values
# ---------------------------------------------------------------------------

def vat_rate() -> float:
    return float(G["vat_percent"])


def selected_hw() -> dict:
    return hw_mod.hardware_by_id(HW, STATE["selected_hardware_id"]) or HW[0]


def annual_energy_report(hw: dict | None = None) -> dict:
    hw = hw or selected_hw()
    extra = float(STORAGE["external_ssd_power_w"])
    if not STATE.get("nas_included_in_power", True):
        extra += float(STORAGE["nas_power_w"])
    if not ENERGY["differentiated"]:
        kwh = calc.energy_annual_kwh(
            int(G["workdays_per_year"]),
            float(ENERGY["daily_load_hours"]),
            float(hw["power_load_w"]),
            float(hw["power_idle_w"]),
            bool(G["always_on"]),
            extra,
        )
        return {"kwh": kwh, "cost": calc.energy_cost(kwh, float(G["electricity_price_netto_per_kwh"]))}
    # Differentiated: each state contributes load hours at a load level.
    total_hours = sum(float(s["hours"]) for s in ENERGY["states"])
    annual_load_hours = total_hours * int(G["workdays_per_year"])
    if annual_load_hours > calc.HOURS_PER_YEAR:
        return {"kwh": 0.0, "cost": 0.0, "invalid": True}
    kwh = 0.0
    load_w = float(hw["power_load_w"]) + extra
    idle_w = float(hw["power_idle_w"]) + extra
    # Scale each state's hours over the year.
    for s in ENERGY["states"]:
        scaled_hours = float(s["hours"]) / total_hours * annual_load_hours
        watts = load_w * float(s["percent_load"]) / 100.0
        kwh += scaled_hours * watts / 1000.0
    if bool(G["always_on"]):
        idle_hours = calc.HOURS_PER_YEAR - annual_load_hours
        kwh += idle_hours * idle_w / 1000.0
    return {"kwh": kwh, "cost": calc.energy_cost(kwh, float(G["electricity_price_netto_per_kwh"]))}


def external_hardware_cost() -> float:
    override = TCO_CFG.get("external_hardware_cost_override")
    if override is not None:
        return float(override)
    return float(STORAGE["external_ssd_cost_netto"]) + float(STORAGE["nas_cost_netto"])


def build_aggregate(include_webodm: bool = True) -> dict:
    return wl_mod.aggregate_ram(STATE["workloads"], AI, WEBODM, include_webodm)


def storage_demand() -> dict:
    raw = calc.raw_project_storage_gb(
        float(WEBODM["photos_per_project"]), float(WEBODM["average_image_mb"])
    )
    drone = calc.total_project_storage_gb(
        raw, int(WEBODM["stored_projects"]), float(WEBODM["intermediate_factor"])
    )
    areas = {
        "macos_programs_gb": float(STORAGE["macos_programs_gb"]),
        "ai_models_gb": float(STORAGE["ai_models_gb"]),
        "vectorworks_qgis_gb": float(STORAGE["vectorworks_qgis_gb"]),
        "databases_gb": float(STORAGE["databases_gb"]),
        "docker_gb": float(STORAGE["docker_gb"]),
        "temp_gb": float(STORAGE["temp_gb"]),
        "drone_projects_gb": drone,
    }
    return {"areas": areas, "raw_project_gb": raw, "drone_projects_gb": drone}


def storage_allocation() -> dict:
    demand = storage_demand()
    areas = demand["areas"]
    assigns = STORAGE["assignments"]
    internal = sum(areas[k] for k, v in assigns.items() if v == "internal" and k in areas)
    external = sum(areas[k] for k, v in assigns.items() if v == "external" and k in areas)
    nas = sum(areas[k] for k, v in assigns.items() if v == "nas" and k in areas)
    return {"internal": internal, "external": external, "nas": nas}


def storage_status(medium: str, used: float, capacity: float, reserve_pct: float) -> str:
    if capacity <= 0:
        return "critical"
    if used > capacity:
        return "critical"
    free = capacity - used
    required_free = capacity * reserve_pct / 100.0
    if free < required_free:
        return "warning"
    return "ok"


def tco_report_for(hw: dict) -> dict:
    energy = annual_energy_report(hw)
    energy_for_tco = {"annual_energy_cost": energy.get("cost", 0.0)}
    return economics.build_tco_report(
        hw,
        vat_rate(),
        TCO_CFG,
        RESALE,
        energy_for_tco,
        float(G["useful_life_years"]),
        external_hardware_cost(),
    )


def performance_report(hw: dict) -> dict:
    agg = build_aggregate()
    ai_res = agg["ai"]
    weights = ai_res["model_weights_gb"]
    active = weights * float(AI["active_parameters_percent"]) / 100.0
    eff = float(PERF["bandwidth_efficiency_percent"])
    bw = float(hw["memory_bandwidth_gbps"])
    tps_ideal = bw / active if active > 0 else 0.0
    tps_eff = bw * eff / 100.0 / active if active > 0 else 0.0
    fits = ai_res["total"] <= float(hw["ram_gb"])
    return {
        "weights": weights,
        "active": active,
        "tps_ideal": tps_ideal,
        "tps_eff": tps_eff,
        "bw": bw,
        "eff": eff,
        "fits": fits,
        "ai_total": ai_res["total"],
    }


def cumulative_econ(years: int, tco_report: dict) -> dict:
    annual_op = tco_report["annual_operating_cost"]
    benefit = ECON["_annual_benefit"]
    labels = [str(i) for i in range(1, years + 1)]
    costs = []
    benefits = []
    cum_cost = tco_report["initial_investment"]
    cum_benefit = 0.0
    for i in range(1, years + 1):
        cum_cost += annual_op
        cum_benefit += benefit
        costs.append(cum_cost)
        benefits.append(cum_benefit)
    breakeven = None
    for i in range(years):
        if benefits[i] >= costs[i]:
            breakeven = i
            break
    return {"labels": labels, "costs": costs, "benefits": benefits, "breakeven": breakeven}


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def kpi(label: str, value: str, help: str = "", delta: str | None = None):
    st.metric(label, value, help=help, delta=delta)


def status_badge(status: str) -> str:
    return {"ok": "✅", "warning": "⚠️", "critical": "❌"}.get(status, "❓")


def render_hardware_selector():
    names = {h["id"]: h["name"] for h in HW}
    sel = st.sidebar.selectbox(
        "Aktive Hardwarekonfiguration",
        list(names.keys()),
        format_func=lambda k: names[k],
        key="sel_hw",
    )
    STATE["selected_hardware_id"] = sel


def render_global_settings():
    st.sidebar.header("Globale Einstellungen")
    G["hardware_budget_netto"] = st.sidebar.slider(
        "Hardwarebudget (netto)", 2000, 20000, int(G["hardware_budget_netto"]), 100, key="g_budget"
    )
    G["vat_percent"] = st.sidebar.slider("Umsatzsteuer (%)", 0, 30, int(G["vat_percent"]), 1, key="g_vat")
    G["employees"] = st.sidebar.slider("Mitarbeiter", 1, 20, int(G["employees"]), 1, key="g_emp")
    G["useful_life_years"] = st.sidebar.slider("Nutzungsdauer (Jahre)", 1, 10, int(G["useful_life_years"]), 1, key="g_years")
    G["workdays_per_year"] = st.sidebar.slider("Arbeitstage jährlich", 100, 365, int(G["workdays_per_year"]), 1, key="g_workdays")
    G["electricity_price_netto_per_kwh"] = st.sidebar.number_input(
        "Strompreis netto (EUR/kWh)", 0.10, 0.60, float(G["electricity_price_netto_per_kwh"]), 0.01, key="g_elec"
    )
    G["ram_reserve_percent"] = st.sidebar.slider("RAM-Sicherheitsreserve (%)", 0, 30, int(G["ram_reserve_percent"]), 1, key="g_ramres")
    G["ssd_reserve_percent"] = st.sidebar.slider("SSD-Sicherheitsreserve (%)", 0, 40, int(G["ssd_reserve_percent"]), 1, key="g_ssdres")
    G["always_on"] = st.sidebar.checkbox("24/7-Betrieb", value=bool(G["always_on"]), key="g_alwayson")
    STATE["display"]["show_brutto"] = st.sidebar.checkbox(
        "Bruttowerte anzeigen", value=bool(STATE["display"]["show_brutto"]), key="g_brutto"
    )


def render_scenario_selector():
    st.sidebar.header("Szenarien")
    names = [s["name"] for s in SCENARIOS]
    default_idx = 0
    choice = st.sidebar.selectbox("Vordefinierte Szenarien", list(range(len(SCENARIOS))),
                                  format_func=lambda i: names[i], key="scenario_sel")
    if st.sidebar.button("Szenario anwenden", use_container_width=True):
        STATE = get_state()
        new_state = state_mod.apply_scenario(STATE, SCENARIOS[choice])
        st.session_state["state"] = new_state
        st.rerun()


def money(value: float) -> str:
    if STATE["display"]["show_brutto"]:
        gross = calc.brutto_from_netto(value, vat_rate())
        return f"{fmt.fmt_eur(gross, vat_label='brutto')}"
    return f"{fmt.fmt_eur(value, vat_label='netto')}"


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

def tab_uebersicht():
    st.header("Übersicht")
    hw = selected_hw()
    netto = calc.netto_from_brutto(float(hw["price_brutto"]), vat_rate())
    agg = build_aggregate()
    total_ram = agg["total"]
    rec_ram = calc.recommended_ram(total_ram, float(G["ram_reserve_percent"]))
    free = calc.free_ram(float(hw["ram_gb"]), total_ram)
    util = calc.utilization_percent(total_ram, float(hw["ram_gb"]))
    en = annual_energy_report()
    tco = tco_report_for(hw)
    econ = economics.economics_report(tco, ECON, int(G["employees"]), int(G["workdays_per_year"]))
    ECON["_annual_benefit"] = econ["annual_benefit"]
    years = int(G["useful_life_years"])
    remaining_budget = float(G["hardware_budget_netto"]) - netto
    residual_pct = calc.residual_percent(RESALE["residual_table"], years)
    resale = calc.resale_value(netto, residual_pct)

    st.info(f"Aktive Konfiguration: **{hw['name']}** · Lieferung {hw['delivery']} · "
            f"{hw['cpu_cores']} CPU / {hw['gpu_cores']} GPU / {hw['neural_cores']} Neural-Kerne")
    if hw.get("derived"):
        st.warning("Diese Konfiguration ist ein **rechnerisch abgeleiteter Preis** "
                   "(Annahme: identischer SSD-Aufpreis von 550 EUR brutto).")

    c = st.columns(4)
    kpi("Anschaffungspreis netto", money(netto))
    kpi("Verbleibendes Hardwarebudget", money(remaining_budget),
        delta=f"{remaining_budget:+,.2f} EUR".replace(".", ","))
    kpi("Gesamter RAM-Bedarf", fmt.fmt_gb(total_ram))
    kpi("RAM inkl. Sicherheitsreserve", fmt.fmt_gb(rec_ram))
    c = st.columns(4)
    kpi("Verbleibender RAM", fmt.fmt_gb(free))
    kpi("RAM-Auslastung", f"{fmt.fmt_percent(util)}", help="Anteil am physischen RAM")
    kpi("Jahresstromverbrauch", fmt.fmt_kwh(en["kwh"]))
    kpi("Jährliche Stromkosten", money(en["cost"]))
    c = st.columns(4)
    kpi("Gesamtkosten (Nutzungsdauer)", money(tco["gross_tco"]))
    kpi("Erwarteter Wiederverkaufswert", money(resale))
    kpi("Effektive TCO", money(tco["effective_tco"]))
    kpi("Monatlich je Mitarbeiter", money(tco["monthly_cost_per_employee"]))
    c = st.columns(4)
    kpi("Kalkulatorischer Jahresnutzen", money(econ["annual_benefit"]),
        help="Zeitersparnis × Personalkosten × Realisierungsquote")
    kpi("Amortisationsdauer",
        fmt.fmt_num(econ["payback_months"], 1) + " Monate" if econ["payback_months"] else "Keine Amortisation")
    kpi("Aufzahlung Generationswechsel", money(calc.upgrade_payment(
        float(RESALE["future_purchase_netto"]), resale)))

    st.subheader("Bewertung der Hardwarekonfigurationen")
    reserve_ok = free >= total_ram * float(G["ram_reserve_percent"]) / 100.0
    rows = []
    for h in HW:
        n = calc.netto_from_brutto(float(h["price_brutto"]), vat_rate())
        a = build_aggregate()
        rows.append({
            "Konfiguration": h["name"],
            "Netto EUR": n,
            "RAM GB": h["ram_gb"],
            "RAM-Bedarf GB": round(a["total"], 1),
            "RAM-Status": wl_mod.ram_status(float(h["ram_gb"]), a["total"], float(G["ram_reserve_percent"])),
            "SSD GB": h["ssd_gb"],
            "Abgeleitet": "Ja" if h.get("derived") else "Nein",
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Bewertung (unabhängig, ohne pauschale Empfehlung)")
    # Per selected hardware only the budget/RAM/SSD checks.
    budget_ok = netto <= float(G["hardware_budget_netto"])
    b = st.columns(5)
    b[0].write(f"Hardwarebudget: {status_badge('ok' if budget_ok else 'critical')} "
               f"{'eingehalten' if budget_ok else 'überschritten'}")
    ram_state = wl_mod.ram_status(float(hw["ram_gb"]), total_ram, float(G["ram_reserve_percent"]))
    b[1].write(f"Physischer RAM: {status_badge(ram_state)}")
    ssd_used = storage_allocation()["internal"]
    ssd_state = storage_status("internal", ssd_used, float(hw["ssd_gb"]), float(G["ssd_reserve_percent"]))
    b[2].write(f"SSD-Kapazität: {status_badge(ssd_state)}")
    st.caption("Grün = ausreichend · Gelb = Sicherheitsreserve unterschritten · Rot = physische Kapazität überschritten")


def tab_hardware():
    st.header("Hardwarevergleich")
    st.markdown("Die Preise stammen aus einem konkreten Apple-Warenkorb vom **29.11.2026**. "
                "Alle Werte sind bearbeitbar. Nettopreise werden dynamisch aus den Bruttopreisen berechnet.")
    st.caption("⚠️ Speicherbandbreiten sind vorläufige Planungsannahmen, keine verifizierten Herstellerangaben.")
    rows = []
    for h in HW:
        n = calc.netto_from_brutto(float(h["price_brutto"]), vat_rate())
        rows.append({
            "ID": h["id"], "Name": h["name"], "Brutto EUR": h["price_brutto"],
            "Netto EUR": round(n, 2), "RAM GB": h["ram_gb"], "SSD GB": h["ssd_gb"],
            "CPU": h["cpu_cores"], "GPU": h["gpu_cores"], "Neural": h["neural_cores"],
            "Bandbreite GB/s": h["memory_bandwidth_gbps"], "TB5": h["thunderbolt5"],
            "Displays": h["max_displays"], "Abgeleitet": h.get("derived"),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("Hardwareparameter bearbeiten")
    hw_id = st.selectbox("Konfiguration auswählen", [h["id"] for h in HW],
                         format_func=lambda i: hw_mod.hardware_by_id(HW, i)["name"], key="hw_edit_sel")
    h = hw_mod.hardware_by_id(HW, hw_id)
    c = st.columns(3)
    h["price_brutto"] = c[0].number_input("Bruttopreis (EUR)", 0.0, 50000.0, float(h["price_brutto"]), 10.0, key=f"hw_{hw_id}_price")
    h["ram_gb"] = c[1].number_input("RAM (GB)", 1, 512, int(h["ram_gb"]), 8, key=f"hw_{hw_id}_ram")
    h["ssd_gb"] = c[2].number_input("SSD (GB)", 1, 8192, int(h["ssd_gb"]), 512, key=f"hw_{hw_id}_ssd")
    c = st.columns(3)
    h["cpu_cores"] = c[0].number_input("CPU-Kerne", 1, 64, int(h["cpu_cores"]), 1, key=f"hw_{hw_id}_cpu")
    h["gpu_cores"] = c[1].number_input("GPU-Kerne", 1, 128, int(h["gpu_cores"]), 1, key=f"hw_{hw_id}_gpu")
    h["memory_bandwidth_gbps"] = c[2].number_input("Speicherbandbreite (GB/s)", 0.0, 4000.0, float(h["memory_bandwidth_gbps"]), 10.0, key=f"hw_{hw_id}_bw")
    c = st.columns(3)
    h["power_idle_w"] = c[0].number_input("Leistung Idle (W)", 0.0, 500.0, float(h["power_idle_w"]), 1.0, key=f"hw_{hw_id}_idlew")
    h["power_load_w"] = c[1].number_input("Leistung Last (W)", 0.0, 1000.0, float(h["power_load_w"]), 1.0, key=f"hw_{hw_id}_loadw")
    st.caption("Der interne SSD-Aufpreis beträgt 550 EUR brutto (462,18 EUR netto bei 19 % MwSt).")


def tab_anwendungen():
    st.header("Anwendungen und Arbeitsspeicher")
    st.caption("Die RAM-Werte sind Planungsannahmen, keine gemessenen Verbrauchswerte oder "
               "offiziellen Systemanforderungen. Zusätzlich fließen dynamisch Sprachmodell, "
               "Inferenz-Runtime, KV-Cache, Agenten, Vision-Modell und WebODM ein – ohne Doppelzählung.")
    cols = st.columns(2)
    for i, w in enumerate(STATE["workloads"]):
        col = cols[i % 2]
        w["active"] = col.checkbox(w["label"], value=bool(w["active"]), key=f"wl_{w['key']}_act")
        w["ram_gb"] = col.slider("RAM (GB)", int(w["min"]), int(w["max"]), int(w["ram_gb"]),
                                 key=f"wl_{w['key']}_ram", disabled=not w["active"])

    agg = build_aggregate()
    total = agg["total"]
    hw = selected_hw()
    rec = calc.recommended_ram(total, float(G["ram_reserve_percent"]))
    free = calc.free_ram(float(hw["ram_gb"]), total)
    util = calc.utilization_percent(total, float(hw["ram_gb"]))
    c = st.columns(4)
    kpi("Gesamter RAM-Bedarf", fmt.fmt_gb(total))
    kpi("Empfohlen (inkl. Reserve)", fmt.fmt_gb(rec))
    kpi("Physischer RAM", fmt.fmt_gb(hw["ram_gb"]))
    kpi("RAM-Auslastung", fmt.fmt_percent(util))
    if total > float(hw["ram_gb"]):
        st.error(f"⚠️ Überlauf: Es fehlen {fmt.fmt_gb(total - float(hw['ram_gb']))} RAM. "
                 "Swap ist kein gleichwertiger Ersatz für Unified Memory.")

    rows = [
        {"name": "96 GB", "breakdown": _breakdown_for_ram(96)},
        {"name": "128 GB", "breakdown": _breakdown_for_ram(128)},
        {"name": "256 GB", "breakdown": _breakdown_for_ram(256)},
    ]
    st.plotly_chart(charts.stacked_ram_chart(rows), use_container_width=True)
    st.caption("Gestapelt nach Ressourcenart. Über physische Kapazität hinausgehender "
               "Speicherbedarf wird als Überlauf ausgewiesen und nicht durch Swap ausgeglichen.")


def _breakdown_for_ram(_ram: float) -> dict:
    # Same demand; physical RAM does not change demand, only fit.
    return build_aggregate()["breakdown"]


def tab_ki():
    st.header("KI-Modelle und Agenten")
    st.caption("Die KI-Plattform wird von mehreren Mitarbeitern genutzt. Parallele Anfragen und "
               "Agenten sind separat konfigurierbar.")
    c1, c2 = st.columns(2)
    with c1:
        AI["enabled"] = st.checkbox("KI aktiviert", value=bool(AI["enabled"]), key="ai_enabled")
        AI["model_name"] = st.text_input("Modellname (optional)", value=AI["model_name"], key="ai_name")
        presets = [8, 14, 20, 27, 32, 70, 120, 235, 400, 671]
        idx = st.selectbox("Vordefinierte Größen", presets, index=presets.index(27) if 27 in presets else 0, key="ai_size")
        AI["parameters_billions"] = st.number_input("Parameter (Milliarden)", 1, 700, int(AI["parameters_billions"]), 1, key="ai_params")
        quants = [2, 3, 4, 5, 6, 8, 16]
        AI["quantization_bits"] = st.selectbox("Quantisierung (Bit)", quants, index=quants.index(4), key="ai_quant")
        AI["quantization_overhead_percent"] = st.slider("Quantisierungs-Overhead (%)", 0, 50, int(AI["quantization_overhead_percent"]), 1, key="ai_over")
        AI["is_moe"] = st.checkbox("MoE-Modell (Mixture of Experts)", value=bool(AI["is_moe"]), key="ai_moe")
        AI["active_parameters_percent"] = st.slider("Aktive Parameter pro Token (%)", 5, 100, int(AI["active_parameters_percent"]), 5, key="ai_actp")
    with c2:
        AI["concurrent_agents"] = st.slider("Gleichzeitig aktive Agenten", 1, min(int(G["employees"]), 20), int(AI["concurrent_agents"]), 1, key="ai_agents")
        AI["context_tokens"] = st.select_slider("Kontextgröße pro Agent", options=[4096, 8192, 16384, 32768, 65536, 131072, 262144],
                                                value=int(AI["context_tokens"]), key="ai_ctx")
        AI["kv_cache_kib_per_token"] = st.slider("KV-Cache pro Token (KiB)", 16, 1024, int(AI["kv_cache_kib_per_token"]), 16, key="ai_kv")
        AI["tool_ram_per_agent_gb"] = st.slider("Tool-Prozesse pro Agent (GB)", 0, 16, int(AI["tool_ram_per_agent_gb"]), 1, key="ai_tool")
        AI["vision_enabled"] = st.checkbox("Zusätzliches Vision-Modell", value=bool(AI["vision_enabled"]), key="ai_vision")
        AI["vision_model_gb"] = st.slider("Vision-Modell (GB)", 0, 64, int(AI["vision_model_gb"]), 1, key="ai_visram", disabled=not AI["vision_enabled"])
        AI["additional_models_gb"] = st.slider("Weitere geladene Modelle (GB)", 0, 128, int(AI["additional_models_gb"]), 1, key="ai_additional")
        AI["runtime_gb"] = st.slider("Inferenz-Runtime (GB)", 0, 32, int(AI["runtime_gb"]), 1, key="ai_runtime")

    if int(AI["concurrent_agents"]) > int(G["employees"]):
        st.warning("Mehr aktive Agenten als Mitarbeiter konfiguriert – bitte korrigieren.")

    st.subheader("Speicherberechnung")
    ai_res = wl_mod.ai_ram(AI)
    c = st.columns(4)
    kpi("Modellgewichte", fmt.fmt_gb(ai_res["model_weights_gb"]),
        help="params × bits/8 × (1+Overhead), in GiB")
    kpi("KV-Cache", fmt.fmt_gb(ai_res["kv_cache_gb"]))
    kpi("Agenten-Tools", fmt.fmt_gb(ai_res["tools_gb"]))
    kpi("KI gesamt", fmt.fmt_gb(ai_res["total"]) if AI["enabled"] else "–")
    if AI["is_moe"]:
        st.caption("Bei MoE-Modellen gehen **alle** Modellgewichte in die Speicherberechnung ein, "
                   "nicht nur die pro Token aktiven Parameter.")
    st.caption("Speicherformeln sind vereinfachte Planungsmodelle; tatsächliche Werte hängen von "
               "Architektur, Inferenzsoftware, Cache-Quantisierung und GPU-Speicherlimits ab.")

    st.subheader("Beispielhafte Anwendungsfälle")
    with st.expander("Drohnenbildverwaltung"):
        st.markdown("Ein Mitarbeiter beauftragt den Agenten: „Organisiere sämtliche Drohnenbilder "
                    "dieses Projekts, extrahiere GPS-, EXIF-, XMP- und RTK-Metadaten, identifiziere "
                    "fehlende Informationen und speichere die Ergebnisse in einer räumlichen Datenbank.“ "
                    "Mögliche Werkzeuge: ExifTool, Python, PostgreSQL, PostGIS.")
    with st.expander("Photogrammetrie"):
        st.markdown("Ein Mitarbeiter beauftragt den Agenten, eine Befliegung aufzubereiten und eine "
                    "Orthofotoberechnung zu starten. Werkzeuge: WebODM, OpenDroneMap, WebODM-API, GDAL, QGIS.")
    with st.expander("Geodatenverarbeitung"):
        st.markdown("Koordinatentransformationen, Rasterverarbeitung, Höhenprofile, Flächenberechnungen, "
                    "Kartenaufbereitung, Punktwolken, räumliche Datenbanken.")
    with st.expander("Dokumentation und Gutachten"):
        st.markdown("Dokumentenanalyse, OCR, Bildzuordnung, Berichtsentwürfe, Tabellen, Zusammenführung von "
                    "Messdaten, Indizierung von Projektdokumenten.")
    with st.expander("Vectorworks"):
        st.markdown("Native macOS-Arbeitsplatzanwendung: CAD-/BIM-Projekte, technische Zeichnungen, "
                    "3D-Darstellungen, Aufbereitung von Vermessungsdaten, Kundendokumentation.")
    with st.expander("Individuelle Automatisierung"):
        st.markdown("Coding Agents, Python-Skripte, wiederkehrende Büroarbeiten, Datei-/Datenbankoperationen, "
                    "automatisierte Verarbeitungsketten.")
    st.caption("Die Agenten bedienen vorhandene Werkzeuge und führen nicht alle fachlichen Berechnungen selbst "
               "durch. Fachlich relevante Ergebnisse müssen durch zuständige Mitarbeiter geprüft werden.")


def tab_photogrammetrie():
    st.header("Photogrammetrie und WebODM")
    st.caption("Das Unternehmen verwendet DJI-Drohnen (teilweise RTK) zur Vermessung und Dokumentation von "
               "Bauwerken. Typische Ergebnisse: Orthofotos, Orthomosaike, Punktwolken, Digitale Geländemodelle, "
               "3D-Rekonstruktionen, georeferenzierte Karten.")
    c1, c2 = st.columns(2)
    with c1:
        WEBODM["enabled"] = st.checkbox("WebODM aktiviert", value=bool(WEBODM["enabled"]), key="wo_en")
        WEBODM["photos_per_project"] = st.slider("Bilder pro Projekt", 0, 5000, int(WEBODM["photos_per_project"]), 50, key="wo_photos")
        WEBODM["average_image_mb"] = st.slider("Durchschnittliche Bilddateigröße (MB)", 5, 100, int(WEBODM["average_image_mb"]), 5, key="wo_imgmb")
        WEBODM["complexity_percent"] = st.slider("Komplexitätsfaktor (%)", 25, 200, int(WEBODM["complexity_percent"]), 5, key="wo_complex")
        WEBODM["concurrent_projects"] = st.slider("Gleichzeitig berechnete Projekte", 1, 3, int(WEBODM["concurrent_projects"]), 1, key="wo_concurrent")
    with c2:
        WEBODM["stored_projects"] = st.slider("Gespeicherte Projekte", 1, 20, int(WEBODM["stored_projects"]), 1, key="wo_stored")
        WEBODM["intermediate_factor"] = st.slider("Faktor für Zwischendaten/Ergebnisse", 2, 15, int(WEBODM["intermediate_factor"]), 1, key="wo_intf")

    ram = wl_mod.webodm_ram(WEBODM)
    st.plotly_chart(charts.webodm_ram_curve(WEBODM["interpolation_points"],
                                            float(WEBODM["photos_per_project"]), ram), use_container_width=True)
    st.caption("Richtwerte (RAM bzw. RAM+Swap): 0→0, 40→4, 250→16, 500→32, 1500→64, 2500→128, 3500→192, "
               "5000→256 GB, linear interpoliert. Orientierungswerte, keine garantierten Anforderungen.")

    st.subheader("Zeitliche Trennung der Betriebsmodi")
    mode = st.radio("Betriebsmodus", ["Tagesbetrieb (KI + Arbeitsplatz)", "Photogrammetriebetrieb",
                                      "Vollständiger gleichzeitiger Mischbetrieb"], key="ph_mode")
    day_agg = build_aggregate(include_webodm=False)
    night_ram = ram
    if mode == "Tagesbetrieb (KI + Arbeitsplatz)":
        total_relevant = day_agg["total"]
        label = "Tagesbetrieb (ohne Photogrammetrie)"
    elif mode == "Photogrammetriebetrieb":
        total_relevant = night_ram + day_agg["total"]
        label = "Photogrammetriebetrieb"
    else:
        total_relevant = build_aggregate(include_webodm=True)["total"]
        label = "Mischbetrieb (alles gleichzeitig)"
    hw = selected_hw()
    util = calc.utilization_percent(total_relevant, float(hw["ram_gb"]))
    c = st.columns(3)
    kpi("Relevanter RAM-Bedarf", fmt.fmt_gb(total_relevant))
    kpi("Modus", label)
    kpi("Auslastung", fmt.fmt_percent(util))
    st.caption("Bei zeitlich getrennten Aufgaben wird der Speicherbedarf nicht vollständig addiert. "
               "WebODM wird hier separat für die Photogrammetrie-Phase kalkuliert.")
    st.warning("⚠️ Apple-GPU-Beschleunigung innerhalb einer Linux-Docker-VM ist nicht mit nativer "
               "Metal-Beschleunigung gleichzusetzen. CUDA steht auf Apple Silicon nicht zur Verfügung. "
               "Keine garantierten WebODM-Verarbeitungszeiten aus CPU-/GPU-Kernzahlen ableiten.")


def tab_ssd():
    st.header("SSD und Massenspeicher")
    st.markdown("Vergleich: interne SSD (1 TB / 2 TB), externe Thunderbolt-NVMe-SSD, NAS über 10-Gbit-Ethernet. "
                "Der interne SSD-Aufpreis beträgt 550 EUR brutto (462,18 EUR netto).")
    c = st.columns(2)
    storage_keys = [("macos_programs_gb", "macOS und Programme"), ("ai_models_gb", "KI-Modelldateien"),
                    ("vectorworks_qgis_gb", "Vectorworks und QGIS"), ("databases_gb", "Datenbanken"),
                    ("docker_gb", "Docker-Images/VDI"), ("temp_gb", "Temporäre Daten")]
    for i, (k, label) in enumerate(storage_keys):
        with c[i % 2]:
            STORAGE[k] = st.slider(f"{label} (GB)", 0, 4000, int(STORAGE[k]), 10, key=f"st_{k}")
    STORAGE["free_reserve_percent"] = st.slider("Gewünschte freie SSD-Reserve (%)", 0, 40,
                                                int(STORAGE["free_reserve_percent"]), 1, key="st_reserve")

    demand = storage_demand()
    raw = demand["raw_project_gb"]
    drone = demand["drone_projects_gb"]
    st.caption(f"Rohdaten pro Projekt: {raw:.1f} GB ({WEBODM['photos_per_project']} Bilder × "
               f"{WEBODM['average_image_mb']} MB). Gespeicherter Projektbedarf: {drone:.1f} GB.")

    st.subheader("Zuordnung zu Speichermedien")
    labels = {
        "macos_programs_gb": "macOS und Programme", "ai_models_gb": "KI-Modelle",
        "vectorworks_qgis_gb": "Vectorworks/QGIS", "databases_gb": "Datenbanken",
        "docker_gb": "Docker/Server", "temp_gb": "Temporäre Daten", "drone_projects_gb": "Drohnenprojekte",
    }
    for k in ["macos_programs_gb", "ai_models_gb", "vectorworks_qgis_gb", "databases_gb",
              "docker_gb", "temp_gb", "drone_projects_gb"]:
        STORAGE["assignments"][k] = st.selectbox(
            labels[k], ["internal", "external", "nas"],
            index=["internal", "external", "nas"].index(STORAGE["assignments"][k]),
            key=f"as_{k}", format_func=lambda v: {"internal": "Interne SSD", "external": "Externe SSD", "nas": "NAS"}[v])

    c = st.columns(4)
    STORAGE["external_ssd_gb"] = c[0].number_input("Externe SSD (GB)", 0, 8000, int(STORAGE["external_ssd_gb"]), 100, key="st_extcap")
    STORAGE["external_ssd_cost_netto"] = c[1].number_input("Externe SSD Kosten (netto)", 0.0, 10000.0, float(STORAGE["external_ssd_cost_netto"]), 10.0, key="st_extcost")
    STORAGE["nas_gb"] = c[2].number_input("NAS-Speicher (GB)", 0, 100000, int(STORAGE["nas_gb"]), 100, key="st_nascap")
    STORAGE["nas_cost_netto"] = c[3].number_input("NAS Kosten (netto)", 0.0, 20000.0, float(STORAGE["nas_cost_netto"]), 10.0, key="st_nascost")

    alloc = storage_allocation()
    hw = selected_hw()
    reserve = float(STORAGE["free_reserve_percent"])
    s_internal = storage_status("internal", alloc["internal"], float(hw["ssd_gb"]), reserve)
    s_external = storage_status("external", alloc["external"], float(STORAGE["external_ssd_gb"]), reserve)
    s_nas = storage_status("nas", alloc["nas"], float(STORAGE["nas_gb"]), reserve)
    c = st.columns(3)
    c[0].metric("Interne SSD belegt", fmt.fmt_gb(alloc["internal"]), help=f"Status {s_internal}")
    c[1].metric("Externe SSD belegt", fmt.fmt_gb(alloc["external"]), help=f"Status {s_external}")
    c[2].metric("NAS belegt", fmt.fmt_gb(alloc["nas"]), help=f"Status {s_nas}")
    c = st.columns(3)
    c[0].metric("Verbleibend intern", fmt.fmt_gb(float(hw["ssd_gb"]) - alloc["internal"]))
    c[1].metric("Verbleibend extern", fmt.fmt_gb(float(STORAGE["external_ssd_gb"]) - alloc["external"]))
    c[2].metric("Verbleibend NAS", fmt.fmt_gb(float(STORAGE["nas_gb"]) - alloc["nas"]))
    for name, state, used, cap in [("Intern", s_internal, alloc["internal"], float(hw["ssd_gb"])),
                                   ("Extern", s_external, alloc["external"], float(STORAGE["external_ssd_gb"])),
                                   ("NAS", s_nas, alloc["nas"], float(STORAGE["nas_gb"]))]:
        if state == "critical":
            st.error(f"{name}: {fmt.fmt_gb(used - cap)} über Kapazität.")

    st.subheader("Vergleich 1 TB vs. 2 TB")
    delta = calc.netto_from_brutto(550.0, vat_rate())
    st.write(f"Aufpreis 2 TB gegenüber 1 TB: brutto 550,00 EUR · netto {delta:.2f} EUR. "
             f"Preis pro zusätzlichem TB (netto): {delta:.2f} EUR.")

    st.subheader("Empfohlene Speicherarchitektur")
    st.markdown("- **Interne SSD:** Betriebssystem, Anwendungen, ausgewählte KI-Modelle und Datenbanken\n"
                "- **Externe Thunderbolt-NVMe:** aktive Projekte, Photogrammetrie und temporäre Daten\n"
                "- **NAS:** Originaldaten, Projektarchive und Backups")
    st.caption("Die freie Kapazität jedes Mediums wird separat berücksichtigt. Ein NAS wird nicht "
               "automatisch als gleichwertiger Ersatz für lokale temporäre SSD-Daten angenommen.")


def tab_performance():
    st.header("Vereinfachte KI-Performance")
    st.caption("⚠️ Dies ist ein **theoretisches Speicherbandbreitenmodell** für bandbreitenlimitierte, "
               "sequenzielle Textgenerierung einer einzelnen Anfrage. Es ist **kein Benchmark**.")
    PERF["bandwidth_efficiency_percent"] = st.slider("Bandbreitenausnutzung (%)", 10, 100,
                                                     int(PERF["bandwidth_efficiency_percent"]), 5, key="perf_eff")
    st.markdown("Nicht berücksichtigt: Prompt-Prefill, Batching, Rechenleistungslimits, Attention-Kosten, "
                "Expert-Routing bei MoE, konkurrierende Anwendungen, Tool-Ausführung, thermische Effekte, "
                "Softwareoptimierungen. Mehrbenutzerleistung wird **nicht** durch simples Dividieren der "
                "Tokens/s durch die Benutzeranzahl als gesicherten Wert dargestellt.")

    items = []
    for h in HW:
        rep = performance_report(h)
        if rep["active"] <= 0:
            continue
        items.append({
            "name": h["name"], "tps_ideal": rep["tps_ideal"], "tps_eff": rep["tps_eff"],
            "bw": rep["bw"], "fits": rep["fits"], "ai_total": rep["ai_total"],
            "ram": float(h["ram_gb"]),
        })
    if items:
        st.plotly_chart(charts.tps_comparison_chart(items), use_container_width=True)
        df = pd.DataFrame([{
            "Konfiguration": i["name"], "Theoretisch Tokens/s": round(i["tps_ideal"]),
            "Geschätzt Tokens/s": round(i["tps_eff"]),
            "Bandbreite GB/s": i["bw"], "KI-RAM GB": round(i["ai_total"]),
            "Passt in RAM": "Ja" if i["fits"] else "Nein",
        } for i in items])
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption("Passt das Modell inkl. benötigter Ressourcen nicht in den Speicher, ist das Ergebnis "
                   "entsprechend gekennzeichnet (siehe Spalte „Passt in RAM“).")

    out_tokens = st.slider("Ausgabe-Tokens", 100, 5000, 1000, 100, key="perf_out")
    tps_map = {}
    for i in items:
        if i["fits"]:
            tps_map[i["name"]] = i["tps_eff"]
    if tps_map:
        st.plotly_chart(charts.tps_output_duration_chart(out_tokens, tps_map), use_container_width=True)

    st.subheader("Manuell pflegbare Benchmark-Tabelle (initial leer)")
    bench = STATE.setdefault("benchmarks", [])
    st.dataframe(pd.DataFrame(bench) if bench else pd.DataFrame(columns=[
        "Hardware", "Modell", "Quantisierung", "Kontext", "Parallele Nutzer",
        "Prefill Tokens/s", "Decode Tokens/s", "Leistungsaufnahme W", "Software", "Quelle", "Datum"]),
        use_container_width=True, hide_index=True)
    st.caption("Diese Tabelle ist bewusst leer. Keine Schätzung darf als Messwert ausgegeben werden.")


def tab_energie():
    st.header("Energieverbrauch")
    st.caption("Angenommene Leistungsaufnahmen des Gesamtsystems an der Steckdose (nicht gemessen).")
    c = st.columns(3)
    for i, h in enumerate(HW):
        with c[i % 3]:
            st.markdown(f"**{h['name']}**")
            h["power_idle_w"] = st.number_input(f"Idle (W)", 0.0, 500.0, float(h["power_idle_w"]), 1.0,
                                                key=f"pw_{h['id']}_idle")
            h["power_load_w"] = st.number_input(f"Last (W)", 0.0, 1000.0, float(h["power_load_w"]), 1.0,
                                                key=f"pw_{h['id']}_load")
    c = st.columns(3)
    ENERGY["daily_load_hours"] = c[0].slider("Laststunden pro Arbeitstag", 0, 24, int(ENERGY["daily_load_hours"]), 1, key="en_loadh")
    STORAGE["external_ssd_power_w"] = c[1].number_input("Leistung externe SSDs (W)", 0.0, 100.0, float(STORAGE["external_ssd_power_w"]), 1.0, key="en_ssdw")
    STORAGE["nas_power_w"] = c[2].number_input("Leistung NAS anteilig (W)", 0.0, 200.0, float(STORAGE["nas_power_w"]), 1.0, key="en_nasw")
    ENERGY["differentiated"] = st.checkbox("Differenzierte Lastzustände", value=bool(ENERGY["differentiated"]), key="en_diff")
    if ENERGY["differentiated"]:
        st.markdown("**Differenzierte Lastzustände (Stunden pro Arbeitstag, Summe wird plausibilisiert):**")
        total_hours = 0.0
        c = st.columns(3)
        for i, s in enumerate(ENERGY["states"]):
            with c[i % 3]:
                s["hours"] = st.slider(s["label"], 0, 24, int(s["hours"]), 1, key=f"en_{s['key']}_h")
                s["percent_load"] = st.slider(f"Last {s['label']} (%)", 0, 100, int(s["percent_load"]), 5, key=f"en_{s['key']}_p")
            total_hours += float(s["hours"])
        if total_hours > 24:
            st.error("Die Summe der Laststunden übersteigt 24 Stunden pro Tag. Zeiträume dürfen nicht doppelt gezählt werden.")

    hw = selected_hw()
    en = annual_energy_report(hw)
    if en.get("invalid"):
        st.error("Konfiguration ungültig: Laststunden übersteigen die Jahresstunden.")
    else:
        years = int(G["useful_life_years"])
        c = st.columns(4)
        kpi("Jahresverbrauch", fmt.fmt_kwh(en["kwh"]))
        kpi("Jährliche Stromkosten", money(en["cost"]))
        kpi("Monatliche Stromkosten", money(en["cost"] / 12))
        kpi("Stromkosten über Nutzungsdauer", money(en["cost"] * years))

        st.subheader("Kostenunterschied Max vs. Ultra")
        for h in HW:
            en_h = annual_energy_report(h)
            if not en_h.get("invalid"):
                st.write(f"{h['name']}: {fmt.fmt_kwh(en_h['kwh'])} · {money(en_h['cost'])}/Jahr")


def tab_resale():
    st.header("Wiederverkauf und Generationswechsel")
    st.caption("Restwerte sind Szenarien, keine empirisch belegten Marktprognosen. Es ist nicht garantiert, "
               "dass ein teures RAM-Upgrade seinen Wert proportional zum Kaufpreis behält.")
    years = int(G["useful_life_years"])
    netto = calc.netto_from_brutto(float(selected_hw()["price_brutto"]), vat_rate())
    residual_pct = calc.residual_percent(RESALE["residual_table"], years)
    resale_val = calc.resale_value(netto, residual_pct)
    dep = calc.depreciation(netto, resale_val)
    md = calc.monthly_depreciation(dep, years)

    RESALE["future_purchase_netto"] = st.number_input("Preis zukünftiger Mac Studio (netto)",
                                                      0.0, 50000.0, float(RESALE["future_purchase_netto"]), 100.0, key="rs_future")
    RESALE["migration_cost"] = st.number_input("Migrationskosten", 0.0, 20000.0, float(RESALE["migration_cost"]), 50.0, key="rs_mig")
    RESALE["selling_cost"] = st.number_input("Verkaufskosten", 0.0, 5000.0, float(RESALE["selling_cost"]), 10.0, key="rs_sell")
    RESALE["sell_brutto"] = st.checkbox("Verkauf umsatzsteuerpflichtig (Brutto)", value=bool(RESALE["sell_brutto"]), key="rs_brutto")

    st.plotly_chart(charts.resale_curves(RESALE["residual_table"], netto), use_container_width=True)

    c = st.columns(4)
    kpi("Restwert nach %d Jahren" % years, money(resale_val))
    kpi("Wertverlust", money(dep))
    kpi("Monatlicher Wertverlust", money(md))
    kpi("Wertverlust je Mitarbeiter", money(dep / max(int(G["employees"]), 1)))
    up = calc.upgrade_payment(float(RESALE["future_purchase_netto"]), resale_val)
    kpi("Aufzahlung Nachfolger", money(up))

    st.subheader("Vergleich Upgrade nach 1–5 Jahren")
    rows = []
    for y in range(1, 6):
        rp = calc.residual_percent(RESALE["residual_table"], y)
        rv = calc.resale_value(netto, rp)
        rows.append({"Jahr": y, "Restwert %": rp, "Verkaufserlös netto": round(rv, 2),
                     "Aufzahlung": round(calc.upgrade_payment(float(RESALE["future_purchase_netto"]), rv), 2)})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Der Netto-Verkaufserlös ist vom ggf. umsatzsteuerpflichtigen Brutto-Verkaufspreis zu unterscheiden.")


def tab_wirtschaft():
    st.header("Wirtschaftlichkeit und Amortisation")
    st.caption("Kalkulatorischer Produktivitätsnutzen: Zeitersparnis ist nicht automatisch zusätzlicher Gewinn.")
    c = st.columns(3)
    ECON["saved_minutes_per_day"] = c[0].slider("Eingesparte Minuten je Mitarbeiter und Tag", 0, 120,
                                                int(ECON["saved_minutes_per_day"]), 1, key="ec_min")
    ECON["hourly_cost"] = c[1].slider("Personalkosten pro Stunde (EUR)", 20, 150, int(ECON["hourly_cost"]), 5, key="ec_hour")
    ECON["realization_percent"] = c[2].slider("Wirtschaftlich nutzbare Zeitersparnis (%)", 0, 100,
                                              int(ECON["realization_percent"]), 5, key="ec_real")

    hw = selected_hw()
    tco = tco_report_for(hw)
    econ = economics.economics_report(tco, ECON, int(G["employees"]), int(G["workdays_per_year"]))
    ECON["_annual_benefit"] = econ["annual_benefit"]
    years = int(G["useful_life_years"])
    total_benefit = econ["annual_benefit"] * years
    c = st.columns(4)
    kpi("Gesparte Stunden/Jahr", fmt.fmt_num(econ["saved_hours"]))
    kpi("Realisiert (Stunden)", fmt.fmt_num(econ["realized_hours"]))
    kpi("Kalkulatorischer Jahresnutzen", money(econ["annual_benefit"]))
    kpi("Jährlicher Nettonutzen", money(econ["annual_net_benefit"]))
    c = st.columns(4)
    kpi("Gesamtnutzen über Nutzungsdauer", money(total_benefit))
    kpi("Nutzen minus effektive TCO", money(econ["net_vs_tco"]))
    kpi("Nutzen je Mitarbeiter", money(econ["benefit_per_employee"]))
    kpi("Break-even: benötigte Min./Tag zur Kostendeckung",
        fmt.fmt_num(econ["required_minutes_for_breakeven"], 1))

    if econ["payback_months"] is not None:
        kpi("Amortisationsdauer", f"{fmt.fmt_num(econ['payback_months'], 1)} Monate")
    else:
        st.error("⚠️ Unter den aktuellen Annahmen wird **keine Amortisation** erreicht "
                 "(jährlicher Nettonutzen nicht positiv).")

    cum = cumulative_econ(years, tco)
    st.plotly_chart(charts.break_even_chart(cum["costs"], cum["benefits"], cum["labels"],
                                            cum["breakeven"]), use_container_width=True)


def tab_strategien():
    st.header("Vergleich der Anschaffungsstrategien")
    st.caption("Betrachtungszeitraum: 5 Jahre. Ein Generationswechsel wird über die vollständigen Kosten "
               "bewertet (Kauf, laufende Kosten, Verkaufserlös, Nachfolgerkauf, Migration, Restwert am Ende), "
               "nicht allein anhand der Aufzahlung.")
    STRAT["horizon_years"] = st.slider("Betrachtungszeitraum (Jahre)", 2, 8, int(STRAT["horizon_years"]), 1, key="st_horizon")
    STRAT["future_purchase_netto"] = st.number_input("Preis Nachfolger (netto)", 0.0, 50000.0,
                                                     float(STRAT["future_purchase_netto"]), 100.0, key="st_future")
    STRAT["migration_cost"] = st.number_input("Migrationskosten je Wechsel", 0.0, 20000.0,
                                              float(STRAT["migration_cost"]), 50.0, key="st_mig")

    def strategy_cfg(hw_id, switch_year):
        h = hw_mod.hardware_by_id(HW, hw_id)
        en = annual_energy_report(h)
        annual_op = en["cost"] + float(TCO_CFG["annual_maintenance_cost"]) + float(TCO_CFG["annual_software_cost"])
        return {
            "purchase_netto": calc.netto_from_brutto(float(h["price_brutto"]), vat_rate()),
            "annual_operating_cost": annual_op,
            "future_purchase_netto": float(STRAT["future_purchase_netto"]),
            "migration_cost": float(STRAT["migration_cost"]),
            "selling_cost": float(RESALE["selling_cost"]),
            "residual_table": RESALE["residual_table"],
            "horizon_years": float(STRAT["horizon_years"]),
        }

    strategies = [
        ("Strategie A: Schneller Einstieg", "m5ultra_96_2t", 3),
        ("Strategie B: Speicherorientiert", "m5max_128_2t", 5),
        ("Strategie C: Langfristiger Rechenknoten", "m5ultra_256_2t", 5),
    ]
    reports = []
    for name, hw_id, switch in strategies:
        scenario = strategy_cfg(hw_id, switch)
        rep = economics.strategy_report({"switch_year": switch}, scenario)
        reports.append({"name": name, "color": charts.HARDWARE_COLORS.get(hw_id, "#888"),
                        "total_cost": rep["total_cost"], "switch": switch, "report": rep})

    st.plotly_chart(charts.strategy_cost_chart(reports), use_container_width=True)
    table = pd.DataFrame([{
        "Strategie": r["name"], "Wechsel nach Jahren": r["switch"],
        "Verkaufserlös (netto)": round(r["report"]["first_resale"], 2),
        "Gesamtkosten 5 Jahre": round(r["report"]["total_cost"], 2),
    } for r in reports])
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.caption("Strategie A: M5 Ultra 96 GB, Generationswechsel nach 2–3 Jahren. "
               "Strategie B: M5 Max 128 GB, mehr Speicher im Budget. "
               "Strategie C: M5 Ultra 256 GB, Reserven für Mischbetrieb.")


def tab_technik():
    st.header("Technische Information")
    st.markdown("""
**Mögliche spätere Softwarearchitektur:**
```
Mitarbeiter
    |
    v
Zentrales Webportal / Open WebUI
    |
    v
Agentenplattform / API-Gateway
    |
    +--> Lokale LLM-Inferenz
    |      MLX / llama.cpp / Metal
    |
    +--> Vision / OCR / Embeddings
    |
    +--> Tool-Ausführung
    |      Python / ExifTool
    |      GDAL / QGIS
    |      WebODM API
    |
    +--> PostgreSQL / PostGIS
    |
    +--> Projektdaten / NAS
```
Die KI-Inferenz läuft bevorzugt nativ unter macOS, um Apple Silicon und Metal zu nutzen. Serverdienste
können je nach Kompatibilität in Docker laufen. Vectorworks und QGIS laufen als reguläre
Arbeitsplatzanwendungen.

**Relevante Modellfamilien für eine spätere Evaluation:** Qwen, Qwen Coder, Qwen-VL, GPT-OSS, DeepSeek,
Gemma, BGE-M3, Whisper, spezialisierte OCR-Modelle. Es werden keine konkreten Modellversionen oder
Leistungswerte erfunden.

**Sicherheitsanforderungen der späteren Plattform:**
- Projektbezogene Berechtigungen
- Isolierte Agentenprozesse
- Schutz der Originaldaten
- Protokollierung ausgeführter Aktionen
- Job Queue für aufwendige Berechnungen
- Fachliche Freigabe technischer Ergebnisse
- Keine ungeprüfte Veränderung oder Löschung von Kundendaten

Diese Seite dient nur der Dokumentation; die eigentliche KI-Plattform wird in diesem Projekt nicht implementiert.
""")


def tab_export():
    st.header("Export und Einstellungen")
    st.subheader("Konfiguration")
    cfg_json = export.config_to_json({k: STATE[k] for k in STATE if k != "hardware"})
    st.download_button("Aktuelle Konfiguration als JSON", cfg_json, "mac_studio_config.json",
                       "application/json", key="dl_cfg")
    up = st.file_uploader("JSON-Konfiguration importieren", type=["json"], key="up_cfg")
    if up is not None:
        try:
            imported = export.config_from_json(up.read().decode("utf-8"))
            for k in imported:
                if k in STATE:
                    STATE[k] = deepcopy(imported[k])
            st.success("Konfiguration importiert.")
            st.rerun()
        except ValueError as e:
            st.error(str(e))

    if st.button("Standardwerte wiederherstellen", key="btn_reset"):
        st.session_state["state"] = state_mod.fresh_state(state_mod.load_defaults())
        st.session_state["state"]["hardware"] = hw_mod.load_hardware()
        st.session_state["state"]["scenarios"] = state_mod.load_scenarios()
        st.rerun()

    st.subheader("CSV-Exporte")
    hw_rows = [{"name": h["name"], "purchase_brutto": h["price_brutto"],
                "purchase_netto": calc.netto_from_brutto(float(h["price_brutto"]), vat_rate()),
                "ram_gb": h["ram_gb"], "ssd_gb": h["ssd_gb"]} for h in HW]
    st.download_button("Hardwarevergleich CSV", export.hardware_comparison_csv(hw_rows),
                       "hardware.csv", "text/csv", key="dl_hw")
    tco = tco_report_for(selected_hw())
    econ = economics.economics_report(tco, ECON, int(G["employees"]), int(G["workdays_per_year"]))
    combined = {**tco, **econ}
    st.download_button("Wirtschaftlichkeit CSV", export.economics_csv(combined),
                       "wirtschaftlichkeit.csv", "text/csv", key="dl_econ")

    st.subheader("Szenarien")
    if st.button("Aktuelles Szenario speichern (Export)", key="btn_save_scenario"):
        scen = {"id": "custom", "name": "Benutzerdefiniertes Szenario",
                "description": "Manuell konfiguriert", "workloads": {
                    w["key"]: {"active": w["active"], "ram_gb": w["ram_gb"]} for w in STATE["workloads"]},
                "ai": {k: AI[k] for k in ["parameters_billions", "quantization_bits", "concurrent_agents",
                                           "context_tokens", "vision_enabled", "is_moe"]},
                "webodm": {"enabled": WEBODM["enabled"], "photos_per_project": WEBODM["photos_per_project"]}}
        st.download_button("Szenario herunterladen", json.dumps(scen, ensure_ascii=False, indent=2),
                           "szenario.json", "application/json", key="dl_scenario")
    st.caption("Der Export enthält sämtliche verwendeten Annahmen, damit Berechnungen nachvollziehbar bleiben.")


def main():
    render_global_settings()
    render_scenario_selector()
    render_hardware_selector()
    st.title("Mac Studio – Engineering & KI-Evaluation")

    tabs = st.tabs([
        "Übersicht", "Hardwarevergleich", "Anwendungen & RAM", "KI-Modelle & Agenten",
        "Photogrammetrie", "SSD & Speicher", "Performance", "Energieverbrauch",
        "Wiederverkauf & Upgrade", "Wirtschaftlichkeit", "Strategien", "Technische Info", "Export & Einstellungen",
    ])
    with tabs[0]:
        tab_uebersicht()
    with tabs[1]:
        tab_hardware()
    with tabs[2]:
        tab_anwendungen()
    with tabs[3]:
        tab_ki()
    with tabs[4]:
        tab_photogrammetrie()
    with tabs[5]:
        tab_ssd()
    with tabs[6]:
        tab_performance()
    with tabs[7]:
        tab_energie()
    with tabs[8]:
        tab_resale()
    with tabs[9]:
        tab_wirtschaft()
    with tabs[10]:
        tab_strategien()
    with tabs[11]:
        tab_technik()
    with tabs[12]:
        tab_export()


if __name__ == "__main__":
    main()