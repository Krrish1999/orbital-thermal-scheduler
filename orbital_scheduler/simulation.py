"""Single-node (legacy) and 8-tile fault-aware simulation engines."""

from dataclasses import dataclass
import numpy as np

from . import config
from .faults import generate_fault_schedule, get_healthy_mask
from .physics import get_eclipse_timing, tile_conduction_in_w
from .schedulers import (
    baseline_scheduler,
    smart_scheduler,
    smart_scheduler_v2,
    smart_scheduler_v3,
)


@dataclass(frozen=True)
class SchedulerPolicy:
    name: str
    mode: str                       # "baseline", "v1", "v2", "v3"
    periodic_checkpoint_s: int      # 0 disables the fixed periodic timer
    pre_eclipse_checkpoint: bool
    fault_isolated: bool            # Per-tile checkpoint isolation on SEU/failure
    blackout_isolated: bool


LEGACY_DISPATCH = {
    "baseline": baseline_scheduler,
    "v1": smart_scheduler,
    "v2": smart_scheduler_v2,
}

BENCHMARK_POLICIES = (
    SchedulerPolicy(
        name="Baseline (Naive)",
        mode="baseline",
        periodic_checkpoint_s=config.PERIODIC_CHECKPOINT_S,
        pre_eclipse_checkpoint=False,
        fault_isolated=False,
        blackout_isolated=False,
    ),
    SchedulerPolicy(
        name="Smart v1",
        mode="v1",
        periodic_checkpoint_s=config.PERIODIC_CHECKPOINT_S,
        pre_eclipse_checkpoint=True,
        fault_isolated=False,
        blackout_isolated=False,
    ),
    SchedulerPolicy(
        name="Smart v2",
        mode="v2",
        periodic_checkpoint_s=config.PERIODIC_CHECKPOINT_S,
        pre_eclipse_checkpoint=True,
        fault_isolated=False,
        blackout_isolated=False,
    ),
    SchedulerPolicy(
        name="Smart v3",
        mode="v3",
        periodic_checkpoint_s=0,
        pre_eclipse_checkpoint=True,
        fault_isolated=True,
        blackout_isolated=False,
    ),
)


def run_simulation(scheduler_fn):
    """Legacy single-node v1/v2 physics engine (kept for compatibility)."""
    dt = config.DT_S
    steps = int(config.TOTAL_TIME_S // dt)
    times_min = np.zeros(steps)
    temps_c = np.zeros(steps)
    socs_pct = np.zeros(steps)
    powers_kw = np.zeros(steps)
    eclipses = np.zeros(steps, dtype=bool)

    temp_k = config.TEMP_INIT_C + 273.15
    battery_wh = config.BATTERY_CAP_WH * config.INIT_SOC_FRAC
    overheat_seconds = 0
    blackout_seconds = 0
    total_compute_kwh = 0.0
    eclipse_compute_kwh = 0.0
    sunrise_temps_c = []

    for i in range(steps):
        t = i * dt
        in_eclipse, t_to_eclipse, t_left_in_eclipse = get_eclipse_timing(t)
        soc_pct = (battery_wh / config.BATTERY_CAP_WH) * 100.0
        temp_c = temp_k - 273.15

        compute_w, shutter_closed = scheduler_fn(
            temp_c, soc_pct, in_eclipse, t_to_eclipse, t_left_in_eclipse
        )
        solar_w = 0.0 if in_eclipse else config.SOLAR_GEN_W
        battery_wh += ((solar_w - compute_w) * dt) / 3600.0
        if battery_wh <= 0.0:
            battery_wh = 0.0
            compute_w = 0.0
            blackout_seconds += dt
        elif battery_wh > config.BATTERY_CAP_WH:
            battery_wh = config.BATTERY_CAP_WH

        shutter_factor = config.SHUTTER_CLOSED_FACTOR if shutter_closed else 1.0
        ext_flux = config.EXT_HEAT_ECLIPSE_W_M2 if in_eclipse else config.EXT_HEAT_SUN_W_M2
        p_ext_w = ext_flux * config.RADIATOR_AREA_M2 * shutter_factor
        p_rad_w = (
            config.EMISSIVITY
            * config.SIGMA
            * config.RADIATOR_AREA_M2
            * shutter_factor
            * (temp_k**4 - config.T_SPACE_K**4)
        )
        temp_k += ((compute_w + p_ext_w - p_rad_w) * dt) / config.THERMAL_MASS_J_K

        step_kwh = (compute_w * dt) / 3_600_000.0
        if (temp_k - 273.15) > config.TEMP_MAX_C:
            overheat_seconds += dt
        total_compute_kwh += step_kwh
        if in_eclipse:
            eclipse_compute_kwh += step_kwh
            if t_left_in_eclipse <= dt:
                sunrise_temps_c.append(temp_k - 273.15)

        times_min[i] = t / 60.0
        temps_c[i] = temp_k - 273.15
        socs_pct[i] = (battery_wh / config.BATTERY_CAP_WH) * 100.0
        powers_kw[i] = compute_w / 1000.0
        eclipses[i] = in_eclipse

    metrics = {
        "peak_temp_c": float(np.max(temps_c)),
        "min_temp_c": float(np.min(temps_c)),
        "overheat_min": overheat_seconds / 60.0,
        "min_soc_pct": float(np.min(socs_pct)),
        "blackout_min": blackout_seconds / 60.0,
        "total_compute_kwh": total_compute_kwh,
        "eclipse_compute_kwh": eclipse_compute_kwh,
        "sunrise_temp_c": float(np.mean(sunrise_temps_c)) if sunrise_temps_c else float("nan"),
    }
    return times_min, temps_c, socs_pct, powers_kw, eclipses, metrics


def run_simulation_8tile(policy, faults, legacy_sensor="max"):
    """
    Simulate the 2x4 panel under a given SchedulerPolicy and fault timeline.

    legacy_sensor defaults to "max" so Baseline/v1/v2 observe the hottest online
    tile instead of being artificially tripped up by a dead tile dragging down
    the array mean. Pass legacy_sensor="mean" to test single-bus averaging.
    """
    dt = config.DT_S
    steps = int(config.TOTAL_TIME_S // dt)
    n_tiles = config.NUM_TILES

    times_min = np.zeros(steps)
    tile_temps_c = np.zeros((steps, n_tiles))
    tile_powers_kw = np.zeros((steps, n_tiles))
    socs_pct = np.zeros(steps)
    eclipses = np.zeros(steps, dtype=bool)
    cum_goodput_kwh = np.zeros(steps)
    healthy_log = np.ones((steps, n_tiles), dtype=bool)
    shutters_closed = np.zeros(steps, dtype=bool)

    temps_k = np.full(n_tiles, config.TEMP_INIT_C + 273.15, dtype=float)
    init_thermal_j = float(np.sum(temps_k)) * config.TILE_THERMAL_MASS_J_K
    init_battery_wh = config.BATTERY_CAP_WH * config.INIT_SOC_FRAC
    battery_wh = init_battery_wh

    fault_starts = {}
    for ev in faults:
        fault_starts.setdefault(ev.start_s, []).append(ev)

    overheat_seconds = 0
    blackout_seconds = 0
    in_blackout_prev = False

    raw_compute_kwh = 0.0
    eclipse_compute_kwh = 0.0
    thermal_loss_kwh = 0.0
    rollback_loss_kwh = 0.0
    effective_goodput_kwh = 0.0
    unsaved_goodput_kwh = 0.0
    rollback_events = 0
    sunrise_temps_c = []

    solar_used_kwh = 0.0
    solar_curtailed_kwh = 0.0
    ext_heat_kwh = 0.0
    rad_heat_kwh = 0.0
    max_abs_cond_sum_w = 0.0

    for step in range(steps):
        t = step * dt
        in_eclipse, t_to_eclipse, t_left_in_eclipse = get_eclipse_timing(t)
        healthy = get_healthy_mask(t, faults)
        soc_pct = (battery_wh / config.BATTERY_CAP_WH) * 100.0
        temps_c = temps_k - 273.15

        if policy.periodic_checkpoint_s > 0 and step > 0 and (t % policy.periodic_checkpoint_s == 0):
            unsaved_goodput_kwh = 0.0
        if policy.pre_eclipse_checkpoint and (not in_eclipse) and 0 < t_to_eclipse <= dt:
            unsaved_goodput_kwh = 0.0

        if t in fault_starts and not policy.fault_isolated and unsaved_goodput_kwh > 0.0:
            rollback_loss_kwh += unsaved_goodput_kwh
            effective_goodput_kwh -= unsaved_goodput_kwh
            unsaved_goodput_kwh = 0.0
            rollback_events += 1

        if policy.mode == "v3":
            tile_cmd_w, shutter_closed = smart_scheduler_v3(
                temps_c, healthy, soc_pct, in_eclipse, t_to_eclipse, t_left_in_eclipse
            )
        else:
            legacy_fn = LEGACY_DISPATCH[policy.mode]
            if np.any(healthy):
                if legacy_sensor == "mean":
                    sensed_temp_c = float(np.mean(temps_c))
                else:
                    sensed_temp_c = float(np.max(temps_c[healthy]))
                total_cmd_w, shutter_closed = legacy_fn(
                    sensed_temp_c, soc_pct, in_eclipse, t_to_eclipse, t_left_in_eclipse
                )
                n_healthy = int(np.sum(healthy))
                tile_cmd_w = np.zeros(n_tiles, dtype=float)
                tile_cmd_w[healthy] = np.clip(total_cmd_w / n_healthy, 0.0, config.TILE_MAX_COMPUTE_W)
            else:
                tile_cmd_w = np.zeros(n_tiles, dtype=float)
                shutter_closed = bool(in_eclipse)

        tile_cmd_w = np.where(healthy, np.clip(tile_cmd_w, 0.0, config.TILE_MAX_COMPUTE_W), 0.0)
        total_power_w = float(np.sum(tile_cmd_w))

        # Clamp partial discharge on blackout entry so electrical energy closes exactly.
        solar_w = 0.0 if in_eclipse else config.SOLAR_GEN_W
        max_deliverable_w = solar_w + (battery_wh * 3600.0) / dt
        in_blackout = False
        curtailed_wh = 0.0

        if total_power_w > max_deliverable_w or (battery_wh <= 0.0 and in_eclipse):
            if total_power_w > max_deliverable_w and total_power_w > 0.0:
                tile_cmd_w = tile_cmd_w * (max_deliverable_w / total_power_w)
            elif total_power_w > max_deliverable_w:
                tile_cmd_w[:] = 0.0
            total_power_w = float(np.sum(tile_cmd_w))
            battery_wh = 0.0
            blackout_seconds += dt
            in_blackout = True
            if not in_blackout_prev and not policy.blackout_isolated and unsaved_goodput_kwh > 0.0:
                rollback_loss_kwh += unsaved_goodput_kwh
                effective_goodput_kwh -= unsaved_goodput_kwh
                unsaved_goodput_kwh = 0.0
                rollback_events += 1
        else:
            battery_wh += ((solar_w - total_power_w) * dt) / 3600.0
            if battery_wh > config.BATTERY_CAP_WH:
                curtailed_wh = battery_wh - config.BATTERY_CAP_WH
                battery_wh = config.BATTERY_CAP_WH

        in_blackout_prev = in_blackout
        solar_curtailed_kwh += curtailed_wh / 1000.0
        solar_used_kwh += (solar_w * dt) / 3_600_000.0 - curtailed_wh / 1000.0

        shutter_factor = config.SHUTTER_CLOSED_FACTOR if shutter_closed else 1.0
        ext_flux = config.EXT_HEAT_ECLIPSE_W_M2 if in_eclipse else config.EXT_HEAT_SUN_W_M2

        p_ext_w = np.full(n_tiles, ext_flux * config.TILE_RADIATOR_AREA_M2 * shutter_factor)
        p_rad_w = (
            config.EMISSIVITY
            * config.SIGMA
            * config.TILE_RADIATOR_AREA_M2
            * shutter_factor
            * (temps_k**4 - config.T_SPACE_K**4)
        )
        p_cond_in_w = tile_conduction_in_w(temps_k)
        max_abs_cond_sum_w = max(max_abs_cond_sum_w, abs(float(np.sum(p_cond_in_w))))

        net_heat_w = tile_cmd_w + p_ext_w + p_cond_in_w - p_rad_w
        temps_k += (net_heat_w * dt) / config.TILE_THERMAL_MASS_J_K
        temps_c_new = temps_k - 273.15

        ext_heat_kwh += float(np.sum(p_ext_w)) * dt / 3_600_000.0
        rad_heat_kwh += float(np.sum(p_rad_w)) * dt / 3_600_000.0

        tile_raw_kwh = (tile_cmd_w * dt) / 3_600_000.0
        over_limit = temps_c_new > config.TEMP_MAX_C
        tile_therm_loss_kwh = np.where(over_limit, tile_raw_kwh * config.THROTTLE_PENALTY_FRAC, 0.0)
        tile_eff_kwh = tile_raw_kwh - tile_therm_loss_kwh

        step_raw_kwh = float(np.sum(tile_raw_kwh))
        step_therm_loss_kwh = float(np.sum(tile_therm_loss_kwh))
        step_eff_kwh = float(np.sum(tile_eff_kwh))

        raw_compute_kwh += step_raw_kwh
        thermal_loss_kwh += step_therm_loss_kwh
        effective_goodput_kwh += step_eff_kwh
        unsaved_goodput_kwh += step_eff_kwh

        if np.any(over_limit):
            overheat_seconds += dt
        if in_eclipse:
            eclipse_compute_kwh += step_raw_kwh
            if t_left_in_eclipse <= dt and np.any(healthy):
                sunrise_temps_c.append(float(np.mean(temps_c_new[healthy])))

        times_min[step] = t / 60.0
        tile_temps_c[step] = temps_c_new
        tile_powers_kw[step] = tile_cmd_w / 1000.0
        socs_pct[step] = (battery_wh / config.BATTERY_CAP_WH) * 100.0
        eclipses[step] = in_eclipse
        cum_goodput_kwh[step] = effective_goodput_kwh
        healthy_log[step] = healthy
        shutters_closed[step] = shutter_closed

    final_thermal_j = float(np.sum(temps_k)) * config.TILE_THERMAL_MASS_J_K
    metrics = {
        "policy": policy.name,
        "peak_temp_c": float(np.max(tile_temps_c)),
        "min_temp_c": float(np.min(tile_temps_c)),
        "overheat_min": overheat_seconds / 60.0,
        "sunrise_temp_c": float(np.mean(sunrise_temps_c)) if sunrise_temps_c else float("nan"),
        "min_soc_pct": float(np.min(socs_pct)),
        "blackout_min": blackout_seconds / 60.0,
        "eclipse_compute_kwh": eclipse_compute_kwh,
        "total_compute_kwh": raw_compute_kwh,
        "thermal_loss_kwh": thermal_loss_kwh,
        "rollback_loss_kwh": rollback_loss_kwh,
        "rollback_events": rollback_events,
        "effective_goodput_kwh": effective_goodput_kwh,
        "elec_balance_err_kwh": (
            (solar_used_kwh - raw_compute_kwh) - (battery_wh - init_battery_wh) / 1000.0
        ),
        "therm_balance_err_kwh": (
            (raw_compute_kwh + ext_heat_kwh - rad_heat_kwh)
            - (final_thermal_j - init_thermal_j) / 3_600_000.0
        ),
        "max_abs_cond_sum_w": max_abs_cond_sum_w,
        "solar_curtailed_kwh": solar_curtailed_kwh,
    }
    return {
        "policy": policy,
        "times_min": times_min,
        "tile_temps_c": tile_temps_c,
        "tile_powers_kw": tile_powers_kw,
        "socs_pct": socs_pct,
        "eclipses": eclipses,
        "cum_goodput_kwh": cum_goodput_kwh,
        "healthy_log": healthy_log,
        "shutters_closed": shutters_closed,
        "metrics": metrics,
    }


def run_v3_benchmark(seed=config.FAULT_SEED, legacy_sensor="max"):
    """Run all four benchmark policies on the same seeded fault timeline."""
    faults = generate_fault_schedule(seed=seed)
    results = {
        policy.name: run_simulation_8tile(policy, faults, legacy_sensor=legacy_sensor)
        for policy in BENCHMARK_POLICIES
    }
    return faults, results
