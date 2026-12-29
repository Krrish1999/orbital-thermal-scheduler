"""Invariant verification and console reporting for the 4-way benchmark."""

import numpy as np

from . import config
from .physics import get_eclipse_timing
from .simulation import BENCHMARK_POLICIES


def verify_simulation_results(results):
    """Assert finiteness, hardware bounds, conservation laws, and v3 targets."""
    for name, res in results.items():
        m = res["metrics"]
        temps = res["tile_temps_c"]
        powers_w = res["tile_powers_kw"] * 1000.0
        socs = res["socs_pct"]
        healthy = res["healthy_log"]

        assert np.all(np.isfinite(temps)), f"{name}: NaN/Inf in tile temperatures"
        assert np.all(np.isfinite(powers_w)), f"{name}: NaN/Inf in tile powers"
        assert np.all(np.isfinite(socs)), f"{name}: NaN/Inf in battery SoC"
        assert np.all(socs >= -1e-9) and np.all(socs <= 100.0 + 1e-9), f"{name}: SoC out of bounds"
        assert np.all(powers_w >= -1e-9) and np.all(powers_w <= config.TILE_MAX_COMPUTE_W + 1e-9), (
            f"{name}: tile power exceeded {config.TILE_MAX_COMPUTE_W:.0f} W cap"
        )
        assert np.all(powers_w[~healthy] == 0.0), f"{name}: offline tile drew nonzero power"
        assert abs(m["elec_balance_err_kwh"]) < 1e-9, f"{name}: electrical balance error"
        assert abs(m["therm_balance_err_kwh"]) < 1e-9, f"{name}: thermal balance error"
        assert m["max_abs_cond_sum_w"] < 1e-9, f"{name}: conduction energy leak"
        goodput_err = abs(
            m["effective_goodput_kwh"]
            - (m["total_compute_kwh"] - m["thermal_loss_kwh"] - m["rollback_loss_kwh"])
        )
        assert goodput_err < 1e-9, f"{name}: goodput accounting mismatch ({goodput_err})"

    base_m = results["Baseline (Naive)"]["metrics"]
    v3_m = results["Smart v3"]["metrics"]
    assert v3_m["overheat_min"] == 0.0, f"Smart v3 overheated: {v3_m['overheat_min']} min"
    assert v3_m["blackout_min"] == 0.0, f"Smart v3 blacked out: {v3_m['blackout_min']} min"
    assert v3_m["min_soc_pct"] >= 29.5, f"Smart v3 min SoC too low: {v3_m['min_soc_pct']}%"
    assert v3_m["effective_goodput_kwh"] > base_m["effective_goodput_kwh"], (
        "Smart v3 must beat Baseline in Effective AI Goodput"
    )


def print_fault_timeline(faults, seed=config.FAULT_SEED):
    print(f"\n=== SPACE RADIATION FAULT TIMELINE (seed={seed}) ===")
    for ev in faults:
        r, c = divmod(ev.tile_idx, config.TILE_COLS)
        start_m = ev.start_s / 60.0
        end_m = ev.end_s / 60.0
        in_ecl, _, _ = get_eclipse_timing(ev.start_s)
        phase = "Eclipse" if in_ecl else "Sunlight"
        if ev.kind == "permanent":
            print(f"  [PERM] Tile {ev.tile_idx} ({r},{c}) | t = {start_m:5.1f} min -> end ({phase})")
        else:
            print(
                f"  [SEU ] Tile {ev.tile_idx} ({r},{c}) | "
                f"t = {start_m:5.1f}–{end_m:5.1f} min ({ev.end_s - ev.start_s} s reboot, {phase})"
            )


def print_comparison_table(results):
    names = [p.name for p in BENCHMARK_POLICIES]
    base_eff = results["Baseline (Naive)"]["metrics"]["effective_goodput_kwh"]

    print("\n=== ORBITAL AI 8-TILE SCHEDULER BENCHMARK (3 ORBITS / 4.7 HOURS) ===")
    header = f"{'Metric':<30} | " + " | ".join(f"{n:<16}" for n in names)
    print(header)
    print("-" * len(header))

    rows = [
        ("Peak Tile Temp (°C)", "peak_temp_c", "{:.1f}"),
        ("Time Any Tile > 85°C (min)", "overheat_min", "{:.1f}"),
        ("Min Tile Temp (°C)", "min_temp_c", "{:.1f}"),
        ("Avg Sunrise Temp (°C)", "sunrise_temp_c", "{:.1f}"),
        ("Min Battery SoC (%)", "min_soc_pct", "{:.1f}"),
        ("Total Blackout Time (min)", "blackout_min", "{:.1f}"),
        ("Raw AI Compute (kWh)", "total_compute_kwh", "{:.2f}"),
        ("Thermal Throttle Loss (kWh)", "thermal_loss_kwh", "{:.2f}"),
        ("Rollback Loss (kWh)", "rollback_loss_kwh", "{:.2f}"),
        ("Effective AI Goodput (kWh)", "effective_goodput_kwh", "{:.2f}"),
    ]
    for label, key, fmt in rows:
        vals = " | ".join(f"{fmt.format(results[n]['metrics'][key]):<16}" for n in names)
        print(f"{label:<30} | {vals}")

    gain_vals = []
    for n in names:
        eff = results[n]["metrics"]["effective_goodput_kwh"]
        pct = ((eff - base_eff) / base_eff) * 100.0
        gain_vals.append(f"{pct:+6.1f}%         ")
    print(f"{'% Goodput Gain vs. Baseline':<30} | " + " | ".join(gain_vals))
