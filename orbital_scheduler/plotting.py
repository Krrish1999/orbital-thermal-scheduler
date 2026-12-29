"""4-panel matplotlib chart for the 8-tile benchmark."""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

from . import config


def plot_results_v3(results, faults, output_path="simulation_results_v3.png", seed=config.FAULT_SEED):
    """Save the 4-panel v3 benchmark figure and show it on interactive backends."""
    plt.rcParams.update({
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "font.size": 9.5,
    })

    t = results["Baseline (Naive)"]["times_min"]
    ecl = results["Baseline (Naive)"]["eclipses"]

    styles = {
        "Baseline (Naive)": dict(color="#dc2626", linestyle="--", linewidth=1.7, zorder=4),
        "Smart v1": dict(color="#64748b", linestyle="-.", linewidth=1.6, zorder=3),
        "Smart v2": dict(color="#d97706", linestyle=(0, (4, 1.8, 1.2, 1.8)), linewidth=1.65, zorder=5),
        "Smart v3": dict(color="#0284c7", linestyle="-", linewidth=2.8, alpha=0.85, zorder=4),
    }

    fig = plt.figure(figsize=(13.8, 11.4), facecolor="#ffffff")
    gs = GridSpec(
        4, 2,
        width_ratios=[1.0, 0.024],
        height_ratios=[1.05, 0.95, 1.0, 1.15],
        hspace=0.22,
        wspace=0.025,
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
    ax4 = fig.add_subplot(gs[3, 0], sharex=ax1)
    cax = fig.add_subplot(gs[3, 1])

    fig.suptitle(
        "Orbital AI 8-Tile Array (8 kW, 2×4 Panel): Fault-Tolerant Thermal-Power Benchmark (v3)",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.975,
    )
    fig.text(
        0.5, 0.949,
        f"500 km LEO • {config.NUM_ORBITS} Orbits (4.7 h) • "
        f"{config.BATTERY_CAP_WH / 1000.0:.1f} kWh Battery • "
        f"{config.RADIATOR_AREA_M2:.0f} m² Radiator • "
        f"Radiation Faults (seed={seed}: {config.NUM_SEU_EVENTS} SEUs + 1 Permanent Failure)",
        ha="center",
        fontsize=9.5,
        color="#475569",
    )

    for ax in (ax1, ax2, ax3):
        ax.set_facecolor("#f8fafc")
        ax.fill_between(
            t, 0, 1, where=ecl, color="#94a3b8", alpha=0.18,
            transform=ax.get_xaxis_transform(), label="Earth Eclipse", zorder=0,
        )
        ax.grid(True, linestyle="--", linewidth=0.6, color="#cbd5e1", alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelbottom=False)

    seu_labeled = False
    perm_labeled = False
    for ev in faults:
        x_m = ev.start_s / 60.0
        if ev.kind == "seu":
            lbl = "SEU (120 s reboot)" if not seu_labeled else None
            ax1.axvline(x_m, color="#7c3aed", linestyle=":", linewidth=1.3, alpha=0.85, label=lbl)
            ax2.axvline(x_m, color="#7c3aed", linestyle=":", linewidth=1.0, alpha=0.45)
            ax3.axvline(x_m, color="#7c3aed", linestyle=":", linewidth=1.0, alpha=0.45)
            seu_labeled = True
        else:
            lbl = "Permanent Tile Fail" if not perm_labeled else None
            ax1.axvline(x_m, color="#991b1b", linestyle="-", linewidth=1.4, alpha=0.85, label=lbl)
            ax2.axvline(x_m, color="#991b1b", linestyle="-", linewidth=1.2, alpha=0.55)
            ax3.axvline(x_m, color="#991b1b", linestyle="-", linewidth=1.2, alpha=0.55)
            perm_labeled = True

    for name, res in results.items():
        ax1.plot(t, np.max(res["tile_temps_c"], axis=1), label=name, **styles[name])
    ax1.axhline(config.TEMP_MAX_C, color="#ef4444", linestyle="--", linewidth=1.2, label="85°C Thermal Limit")
    ax1.set_ylim(20, 99)
    ax1.set_ylabel("Max Tile Temp (°C)", fontweight="bold", color="#1e293b")
    ax1.set_title("Peak Tile Temperature Across 8-Tile Array", loc="left", fontsize=10,
                  fontweight="bold", color="#1e293b", pad=4)

    for ev in faults:
        x_m = ev.start_s / 60.0
        tag = f"PERM\nT{ev.tile_idx}" if ev.kind == "permanent" else f"SEU\nT{ev.tile_idx}"
        tag_color = "#991b1b" if ev.kind == "permanent" else "#6d28d9"
        ax1.text(
            x_m, 97.6, tag, ha="center", va="top", fontsize=7.5, fontweight="bold",
            color=tag_color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor=tag_color, alpha=0.88, lw=0.7),
        )
    ax1.legend(loc="center left", bbox_to_anchor=(1.015, 0.5), fontsize=8.4, frameon=True,
               facecolor="#ffffff", edgecolor="#cbd5e1")

    for name, res in results.items():
        ax2.plot(t, res["socs_pct"], label=name, **styles[name])
    ax2.axhline(config.V3_ECLIPSE_FLOOR_SOC_PCT, color="#16a34a", linestyle=":", linewidth=1.4, label="30% v2/v3 Floor")
    ax2.axhline(config.MIN_SOC_PCT, color="#b45309", linestyle=":", linewidth=1.3, label="20% Hard Floor")
    ax2.set_ylim(-5, 108)
    ax2.set_ylabel("Battery SoC (%)", fontweight="bold", color="#1e293b")
    ax2.set_title("Shared 3.5 kWh Battery State of Charge", loc="left", fontsize=10,
                  fontweight="bold", color="#1e293b", pad=4)
    ax2.legend(loc="center left", bbox_to_anchor=(1.015, 0.5), fontsize=8.4, frameon=True,
               facecolor="#ffffff", edgecolor="#cbd5e1")

    for name, res in results.items():
        eff_final = res["metrics"]["effective_goodput_kwh"]
        ax3.plot(t, res["cum_goodput_kwh"], label=f"{name} ({eff_final:.2f} kWh)", **styles[name])
    ax3.set_ylabel("Effective Goodput (kWh)", fontweight="bold", color="#1e293b")
    ax3.set_title(
        "Cumulative Effective AI Goodput (Net of >85°C Throttling & Crash Rollbacks)",
        loc="left", fontsize=10, fontweight="bold", color="#1e293b", pad=4,
    )
    ax3.legend(loc="center left", bbox_to_anchor=(1.015, 0.5), fontsize=8.4, frameon=True,
               facecolor="#ffffff", edgecolor="#cbd5e1")

    v3_temps = results["Smart v3"]["tile_temps_c"].T
    im = ax4.imshow(
        v3_temps,
        aspect="auto",
        origin="upper",
        extent=[t[0], t[-1], config.NUM_TILES - 0.5, -0.5],
        cmap="RdYlBu_r",
        vmin=25.0,
        vmax=85.0,
        interpolation="nearest",
    )
    ax4.set_yticks(range(config.NUM_TILES))
    ax4.set_yticklabels(
        [f"Tile {i} ({i // config.TILE_COLS},{i % config.TILE_COLS})" for i in range(config.NUM_TILES)],
        fontsize=8.5,
    )
    ax4.set_ylabel("2×4 Panel Tile", fontweight="bold", color="#1e293b")
    ax4.set_xlabel("Mission Time (Minutes)", fontweight="bold", color="#1e293b")
    ax4.set_title(
        "Smart v3 Per-Tile Temperature Heatmap (Cool Failed Tile Acts as Passive Sink; Neighbors Absorb Load)",
        loc="left", fontsize=10, fontweight="bold", color="#1e293b", pad=4,
    )
    ax4.set_xlim(t[0], t[-1])

    ecl_edges = np.where(np.diff(ecl.astype(int)) != 0)[0]
    for edge_idx in ecl_edges:
        ax4.axvline(t[edge_idx], color="#ffffff", linestyle="--", linewidth=0.9, alpha=0.65)

    for ev in faults:
        x0 = ev.start_s / 60.0
        w = (ev.end_s - ev.start_s) / 60.0
        edge_col = "#111827" if ev.kind == "permanent" else "#7c3aed"
        lw = 1.6 if ev.kind == "permanent" else 1.4
        ls = "-" if ev.kind == "permanent" else ":"
        rect = Rectangle(
            (x0, ev.tile_idx - 0.48), w, 0.96, fill=False,
            edgecolor=edge_col, linewidth=lw, linestyle=ls, zorder=5,
        )
        ax4.add_patch(rect)
        if ev.kind == "permanent":
            ax4.text(
                x0 + w * 0.5, ev.tile_idx, "OFFLINE (PERM FAIL)",
                ha="center", va="center", fontsize=8.0, fontweight="bold",
                color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#ffffff", alpha=0.78, edgecolor="none"),
            )
        else:
            ax4.text(
                x0 + w * 0.5, ev.tile_idx, "SEU",
                ha="center", va="center", fontsize=6.8, fontweight="bold",
                color="#4c1d95",
                bbox=dict(boxstyle="round,pad=0.1", facecolor="#ffffff", alpha=0.82, edgecolor="none"),
            )

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Tile Temp (°C)", fontweight="bold", color="#1e293b")
    cbar.ax.tick_params(labelsize=8.5)

    fig.subplots_adjust(left=0.09, right=0.815, top=0.915, bottom=0.055)
    fig.savefig(output_path, dpi=200, facecolor="#ffffff")
    print(f"\nSaved publication chart to: {output_path}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
