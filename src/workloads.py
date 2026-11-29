"""Workload and resource demand aggregation."""

from __future__ import annotations

from . import calculations as calc


def workload_ram(workloads: list[dict]) -> dict:
    """Sum active static workloads (application RAM).

    Returns the total and a breakdown of active items.
    """
    total = 0.0
    active = []
    for w in workloads:
        if w.get("active"):
            ram = float(w.get("ram_gb", 0.0))
            total += ram
            active.append({"key": w["key"], "label": w["label"], "ram_gb": ram})
    return {"total": total, "active": active}


def ai_ram(ai: dict) -> dict:
    """Aggregate AI-related RAM demand."""
    weights = calc.model_weights_gb(
        float(ai["parameters_billions"]),
        float(ai["quantization_bits"]),
        float(ai["quantization_overhead_percent"]),
    )
    kv = calc.kv_cache_gb(
        int(ai["concurrent_agents"]),
        int(ai["context_tokens"]),
        float(ai["kv_cache_kib_per_token"]),
    )
    tools = calc.agent_tools_gb(
        int(ai["concurrent_agents"]), float(ai["tool_ram_per_agent_gb"])
    )
    total = calc.ai_total_ram_gb(
        weights,
        float(ai["runtime_gb"]),
        kv,
        tools,
        float(ai["vision_model_gb"]),
        float(ai["additional_models_gb"]),
        bool(ai["enabled"]),
    )
    return {
        "model_weights_gb": weights,
        "kv_cache_gb": kv,
        "tools_gb": tools,
        "total": total,
    }


def webodm_ram(webodm: dict) -> float:
    return calc.webodm_ram_gb(
        float(webodm["photos_per_project"]),
        float(webodm["complexity_percent"]),
        int(webodm["concurrent_projects"]),
        webodm["interpolation_points"],
        bool(webodm["enabled"]),
    )


def aggregate_ram(
    workloads: list[dict],
    ai: dict,
    webodm: dict,
    include_webodm: bool = True,
) -> dict:
    """Total RAM demand and per-category breakdown.

    No resource is double counted: WebODM is a separate category and is not
    included in the static Docker/Server services workload.
    """
    wl = workload_ram(workloads)
    ai_res = ai_ram(ai)
    webodm_total = webodm_ram(webodm) if include_webodm else 0.0

    breakdown = {
        "workloads_gb": wl["total"],
        "ai_model_weights_gb": ai_res["model_weights_gb"] if ai.get("enabled") else 0.0,
        "ai_runtime_gb": float(ai.get("runtime_gb", 0.0)) if ai.get("enabled") else 0.0,
        "ai_kv_cache_gb": ai_res["kv_cache_gb"] if ai.get("enabled") else 0.0,
        "ai_tools_gb": ai_res["tools_gb"] if ai.get("enabled") else 0.0,
        "ai_vision_gb": float(ai.get("vision_model_gb", 0.0)) if ai.get("enabled") else 0.0,
        "ai_additional_gb": float(ai.get("additional_models_gb", 0.0)) if ai.get("enabled") else 0.0,
        "webodm_gb": webodm_total,
    }
    total = sum(breakdown.values())
    return {"total": total, "breakdown": breakdown, "workload": wl, "ai": ai_res}


def ram_status(hardware_ram_gb: float, total_ram_gb: float, reserve_percent: float) -> str:
    """Return 'ok', 'warning' or 'critical' for RAM fit."""
    if total_ram_gb > hardware_ram_gb:
        return "critical"
    free = hardware_ram_gb - total_ram_gb
    required_free = total_ram_gb * reserve_percent / 100.0
    if free < required_free:
        return "warning"
    return "ok"