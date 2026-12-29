"""Thermal-power scheduling policies: Baseline, Smart v1, Smart v2, and Smart v3."""

import numpy as np

from . import config
from .physics import equilibrium_compute_w, tile_conduction_in_w


def _dynamic_eclipse_budget_w(soc_pct, time_left_in_eclipse_s, floor_soc_pct, base_w, slope_w):
    """
    Allocate remaining battery energy above floor_soc_pct over the rest of eclipse.

    The linear taper front-loads power while tiles are warm (higher T^4 rejection)
    and is integral-balanced plus step-capped so SoC lands right at floor_soc_pct.
    """
    avail_wh = max(0.0, (soc_pct - floor_soc_pct) / 100.0 * config.BATTERY_CAP_WH)
    rem_h = max(time_left_in_eclipse_s, config.DT_S) / 3600.0
    u_frac = float(np.clip(time_left_in_eclipse_s / config.ECLIPSE_DURATION_S, 0.0, 1.0))
    w_now = base_w + slope_w * u_frac
    w_avg = base_w + 0.5 * slope_w * u_frac
    step_cap_w = avail_wh / (config.DT_S / 3600.0)
    return min((avail_wh / rem_h) * (w_now / w_avg), step_cap_w)


def baseline_scheduler(temp_c, soc_pct, in_eclipse, time_to_eclipse_s, time_left_in_eclipse_s=0.0):
    """Naive baseline: ask for 100% compute until the battery dies in eclipse."""
    if soc_pct <= 0.0 and in_eclipse:
        return 0.0, False
    return config.MAX_COMPUTE_W, False


def smart_scheduler(temp_c, soc_pct, in_eclipse, time_to_eclipse_s, time_left_in_eclipse_s=0.0):
    """v1: pre-eclipse ramp-down, closed-shutter keep-warm, and stepped throttling."""
    if in_eclipse:
        if soc_pct <= config.MIN_SOC_PCT:
            return 400.0, True
        if temp_c < 10.0:
            return 2200.0, True
        return 1400.0, True

    if 0 < time_to_eclipse_s <= 300:
        return 3500.0, False

    if temp_c >= 82.0:
        return 5200.0, False
    if temp_c >= 76.0:
        return 6600.0, False
    return config.MAX_COMPUTE_W, False


def smart_scheduler_v2(temp_c, soc_pct, in_eclipse, time_to_eclipse_s, time_left_in_eclipse_s=0.0):
    """v2: dynamic eclipse budget, open-shutter pre-cooling, and proportional control."""
    if in_eclipse:
        shutter_closed = temp_c < config.V2_SHUTTER_CLOSE_BELOW_C
        shutter_factor = config.SHUTTER_CLOSED_FACTOR if shutter_closed else 1.0

        if soc_pct <= config.MIN_SOC_PCT:
            return 400.0, True

        dyn_budget_w = _dynamic_eclipse_budget_w(
            soc_pct,
            time_left_in_eclipse_s,
            config.V2_ECLIPSE_FLOOR_SOC_PCT,
            config.V2_FRONTLOAD_BASE,
            config.V2_FRONTLOAD_SLOPE,
        )
        p_eq_ecl = equilibrium_compute_w(
            config.V2_TARGET_TEMP_C,
            config.EXT_HEAT_ECLIPSE_W_M2,
            config.RADIATOR_AREA_M2,
            shutter_factor,
        )
        p_therm_cap_w = p_eq_ecl + config.V2_KP_W_PER_C * (config.V2_TARGET_TEMP_C - temp_c)

        compute_w = min(dyn_budget_w, p_therm_cap_w)
        if temp_c < 10.0:
            compute_w = max(compute_w, 2200.0)
        return float(np.clip(compute_w, 400.0, config.MAX_COMPUTE_W)), shutter_closed

    p_cap_w = (
        3500.0
        if config.V2_CHECKPOINT_WINDOW_S > 0 and 0 < time_to_eclipse_s <= config.V2_CHECKPOINT_WINDOW_S
        else config.MAX_COMPUTE_W
    )
    p_eq_sun = equilibrium_compute_w(
        config.V2_TARGET_TEMP_C,
        config.EXT_HEAT_SUN_W_M2,
        config.RADIATOR_AREA_M2,
        shutter_factor=1.0,
    )
    compute_w = p_eq_sun + config.V2_KP_W_PER_C * (config.V2_TARGET_TEMP_C - temp_c)
    return float(np.clip(compute_w, 0.0, p_cap_w)), False


def smart_scheduler_v3(
    temps_c,
    tile_healthy,
    soc_pct,
    in_eclipse,
    time_to_eclipse_s,
    time_left_in_eclipse_s=0.0,
):
    """
    v3: per-tile thermal-aware scheduler with immediate fault redistribution.

    Uses local Stefan-Boltzmann + panel-conduction feedforward and a one-step
    discrete ceiling guard so cooler tiles adjacent to failed/rebooting tiles
    automatically absorb more load while keeping every tile below 85°C.
    """
    tile_powers_w = np.zeros(config.NUM_TILES, dtype=float)
    if not np.any(tile_healthy):
        return tile_powers_w, bool(in_eclipse)

    min_healthy_c = float(np.min(temps_c[tile_healthy]))
    shutter_closed = bool(in_eclipse and min_healthy_c < config.V3_SHUTTER_CLOSE_BELOW_C)
    shutter_factor = config.SHUTTER_CLOSED_FACTOR if shutter_closed else 1.0
    ext_flux = config.EXT_HEAT_ECLIPSE_W_M2 if in_eclipse else config.EXT_HEAT_SUN_W_M2

    temps_k = temps_c + 273.15
    cond_in_w = tile_conduction_in_w(temps_k)

    p_eq_base_w = equilibrium_compute_w(
        config.V3_TARGET_TEMP_C, ext_flux, config.TILE_RADIATOR_AREA_M2, shutter_factor
    )
    p_rad_now_w = (
        config.EMISSIVITY
        * config.SIGMA
        * config.TILE_RADIATOR_AREA_M2
        * shutter_factor
        * (temps_k**4 - config.T_SPACE_K**4)
    )
    p_ext_tile_w = ext_flux * config.TILE_RADIATOR_AREA_M2 * shutter_factor

    p_cap_w = np.zeros(config.NUM_TILES, dtype=float)
    for i in range(config.NUM_TILES):
        if not tile_healthy[i]:
            continue
        # Subtract incoming conduction so a cooler dead neighbor raises p_cap_w[i].
        p_eq_i = p_eq_base_w - cond_in_w[i]
        p_ctrl_i = p_eq_i + config.V3_KP_TILE_W_PER_C * (config.V3_TARGET_TEMP_C - temps_c[i])
        p_step_safe_i = (
            (p_rad_now_w[i] - p_ext_tile_w - cond_in_w[i])
            + config.TILE_THERMAL_MASS_J_K * (config.V3_MAX_STEP_TEMP_C - temps_c[i]) / config.DT_S
        )
        p_cap_w[i] = float(
            np.clip(p_ctrl_i, 0.0, min(config.TILE_MAX_COMPUTE_W, max(0.0, p_step_safe_i)))
        )

    total_cap_w = float(np.sum(p_cap_w))
    if total_cap_w <= 0.0:
        return tile_powers_w, shutter_closed

    if not in_eclipse:
        return p_cap_w, False

    if soc_pct <= config.MIN_SOC_PCT:
        total_budget_w = config.V3_SURVIVAL_LOAD_W
    else:
        total_budget_w = _dynamic_eclipse_budget_w(
            soc_pct,
            time_left_in_eclipse_s,
            config.V3_ECLIPSE_FLOOR_SOC_PCT,
            config.V3_FRONTLOAD_BASE,
            config.V3_FRONTLOAD_SLOPE,
        )
        if min_healthy_c < config.V3_COLD_BOOST_BELOW_C:
            total_budget_w = max(total_budget_w, config.V3_COLD_BOOST_W)

    target_w = min(total_budget_w, total_cap_w)
    tile_powers_w = p_cap_w * (target_w / total_cap_w)
    return tile_powers_w, shutter_closed
