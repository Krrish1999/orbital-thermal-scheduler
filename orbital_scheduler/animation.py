"""Animated GIF and standalone interactive HTML generators for the v3 benchmark."""

import json
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyBboxPatch, Wedge

from . import config


def _select_animation_indices(times_s, faults, stride=12):
    """Subsample timeline evenly while ensuring every fault window is visible."""
    n = len(times_s)
    idxs = set(range(0, n, stride))
    idxs.add(n - 1)
    for ev in faults:
        for t_s in (ev.start_s, ev.start_s + 60):
            i = int(np.clip(round(t_s / config.DT_S), 0, n - 1))
            idxs.add(i)
    return sorted(idxs)


def build_playback_payload(results, faults, seed=config.FAULT_SEED, stride=3):
    """Pack subsampled simulation arrays into a compact JSON-serializable dict."""
    t_min = results["Baseline (Naive)"]["times_min"]
    n = len(t_min)
    idxs = set(range(0, n, stride))
    idxs.add(n - 1)
    for ev in faults:
        start_i = int(np.clip(ev.start_s // config.DT_S, 0, n - 1))
        end_i = int(np.clip(min(ev.end_s, config.TOTAL_TIME_S - config.DT_S) // config.DT_S, 0, n - 1))
        idxs.add(start_i)
        idxs.add(min(start_i + 1, n - 1))
        idxs.add(end_i)
    idxs = sorted(idxs)

    policies = {}
    for name, res in results.items():
        m = res["metrics"]
        policies[name] = {
            "tileTemps": np.round(res["tile_temps_c"][idxs], 1).tolist(),
            "tilePowersW": np.round(res["tile_powers_kw"][idxs] * 1000.0).astype(int).tolist(),
            "maxTemp": np.round(np.max(res["tile_temps_c"][idxs], axis=1), 1).tolist(),
            "soc": np.round(res["socs_pct"][idxs], 1).tolist(),
            "goodput": np.round(res["cum_goodput_kwh"][idxs], 2).tolist(),
            "healthy": res["healthy_log"][idxs].astype(int).tolist(),
            "shutterClosed": res["shutters_closed"][idxs].astype(int).tolist(),
            "summary": {
                "peakTemp": round(m["peak_temp_c"], 1),
                "overheatMin": round(m["overheat_min"], 1),
                "minSoc": round(m["min_soc_pct"], 1),
                "blackoutMin": round(m["blackout_min"], 1),
                "rawKwh": round(m["total_compute_kwh"], 2),
                "throttleLossKwh": round(m["thermal_loss_kwh"], 2),
                "rollbackLossKwh": round(m["rollback_loss_kwh"], 2),
                "goodputKwh": round(m["effective_goodput_kwh"], 2),
            },
        }

    return {
        "meta": {
            "seed": seed,
            "orbitPeriodMin": config.ORBIT_PERIOD_S / 60.0,
            "eclipseDurationMin": config.ECLIPSE_DURATION_S / 60.0,
            "totalTimeMin": config.TOTAL_TIME_S / 60.0,
            "numOrbits": config.NUM_ORBITS,
            "rows": config.TILE_ROWS,
            "cols": config.TILE_COLS,
            "tileMaxW": config.TILE_MAX_COMPUTE_W,
            "tempMaxC": config.TEMP_MAX_C,
            "couplingWK": config.TILE_COUPLING_W_K,
            "batteryCapWh": config.BATTERY_CAP_WH,
            "eclipseFloorPct": config.V3_ECLIPSE_FLOOR_SOC_PCT,
            "hardFloorPct": config.MIN_SOC_PCT,
        },
        "timesMin": np.round(t_min[idxs], 2).tolist(),
        "eclipse": results["Baseline (Naive)"]["eclipses"][idxs].astype(int).tolist(),
        "faults": [
            {
                "kind": ev.kind,
                "tile": ev.tile_idx,
                "startMin": round(ev.start_s / 60.0, 2),
                "endMin": round(ev.end_s / 60.0, 2),
            }
            for ev in faults
        ],
        "policyOrder": list(results.keys()),
        "policies": policies,
    }


def _orbit_angle_rad(t_min):
    """Map orbit phase so sunlit arc spans the left side and eclipse sits on the right."""
    period = config.ORBIT_PERIOD_S / 60.0
    sunlit = period - config.ECLIPSE_DURATION_S / 60.0
    ecl = config.ECLIPSE_DURATION_S / 60.0
    t_in = t_min % period
    ecl_half = np.pi * (ecl / period)
    if t_in < sunlit:
        frac = t_in / sunlit
        return ecl_half + frac * (2.0 * np.pi - 2.0 * ecl_half)
    frac = (t_in - sunlit) / ecl
    return -ecl_half + frac * (2.0 * ecl_half)


def render_animation_gif(
    results,
    faults,
    output_path="simulation_animation_v3.gif",
    seed=config.FAULT_SEED,
    fps=14,
    stride=12,
):
    """Render an animated GIF showing orbit phase, 2x4 tile arrays, and metric race."""
    base = results["Baseline (Naive)"]
    v3 = results["Smart v3"]
    t_all = base["times_min"]
    times_s = t_all * 60.0
    frame_idxs = _select_animation_indices(times_s, faults, stride=stride)

    bg = "#0b1120"
    card = "#111827"
    border = "#334155"
    fg = "#e2e8f0"
    muted = "#94a3b8"
    cmap = matplotlib.colormaps["RdYlBu_r"]
    norm = Normalize(vmin=22.0, vmax=88.0)

    fig = plt.figure(figsize=(11.2, 6.3), facecolor=bg)
    gs = GridSpec(
        2, 3,
        height_ratios=[1.25, 0.9],
        width_ratios=[1.0, 1.05, 1.05],
        hspace=0.34,
        wspace=0.18,
        left=0.055,
        right=0.975,
        top=0.86,
        bottom=0.09,
    )

    ax_orb = fig.add_subplot(gs[0, 0], facecolor=card)
    ax_base_grid = fig.add_subplot(gs[0, 1], facecolor=card)
    ax_v3_grid = fig.add_subplot(gs[0, 2], facecolor=card)
    ax_soc = fig.add_subplot(gs[1, :2], facecolor=card)
    ax_gp = fig.add_subplot(gs[1, 2], facecolor=card)

    title_text = fig.suptitle(
        "Orbital AI 8-Tile Scheduler  •  Baseline vs. Smart v3",
        fontsize=13.5, fontweight="bold", color=fg, y=0.955,
    )
    clock_text = fig.text(
        0.5, 0.905, "", ha="center", fontsize=9.8, color=muted, family="monospace"
    )

    # Orbit panel static elements
    ax_orb.set_xlim(-1.55, 1.72)
    ax_orb.set_ylim(-1.32, 1.32)
    ax_orb.set_aspect("equal")
    ax_orb.set_xticks([])
    ax_orb.set_yticks([])
    for sp in ax_orb.spines.values():
        sp.set_edgecolor(border)
    ax_orb.set_title("500 km LEO Orbit", color=fg, fontsize=10, fontweight="bold", pad=6)

    # Sun rays entering from left
    for ry in (-0.85, -0.45, 0.0, 0.45, 0.85):
        ax_orb.annotate(
            "", xy=(-1.12, ry), xytext=(-1.48, ry),
            arrowprops=dict(arrowstyle="->", color="#fbbf24", lw=1.2, alpha=0.6),
        )
    ax_orb.text(-1.46, 1.07, "SUN", color="#fbbf24", fontsize=7.8, fontweight="bold")

    # Eclipse shadow zone matching the exact angular eclipse fraction of the orbit
    ecl_half_deg = 180.0 * (config.ECLIPSE_DURATION_S / config.ORBIT_PERIOD_S)
    ecl_sector = Wedge(
        (0, 0), 1.09, -ecl_half_deg, ecl_half_deg,
        facecolor="#020617", alpha=0.68, edgecolor="#334155", lw=0.8, zorder=1,
    )
    ax_orb.add_patch(ecl_sector)
    ax_orb.text(1.24, 0.72, "ECLIPSE", color="#94a3b8", fontsize=7.2, ha="center", fontweight="bold")

    # Orbit path & Earth
    orbit_ring = Circle((0, 0), 1.0, fill=False, edgecolor="#475569", linestyle="--", lw=1.1, zorder=2)
    earth_day = Wedge((0, 0), 0.56, 90, 270, facecolor="#0ea5e9", edgecolor="#38bdf8", lw=1.0, zorder=3)
    earth_night = Wedge((0, 0), 0.56, -90, 90, facecolor="#0f172a", edgecolor="#334155", lw=1.0, zorder=3)
    ax_orb.add_patch(orbit_ring)
    ax_orb.add_patch(earth_day)
    ax_orb.add_patch(earth_night)
    ax_orb.text(0, 0, "Earth", color="#e0f2fe", fontsize=7.5, ha="center", va="center", zorder=4)

    sat_dot, = ax_orb.plot([], [], "o", markersize=11, markeredgecolor="#ffffff", markeredgewidth=1.4, zorder=6)
    phase_badge = ax_orb.text(
        0.08, -1.16, "", ha="center", va="center", fontsize=8.0, fontweight="bold",
        color="#0b1120",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fbbf24", edgecolor="none"),
    )
    fault_badge = ax_orb.text(
        0.08, 1.16, "", ha="center", va="center", fontsize=7.4, fontweight="bold",
        color="#ffffff", visible=False,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#991b1b", edgecolor="none"),
    )

    # Tile grid panels
    def setup_grid(ax, label):
        ax.set_xlim(-0.08, config.TILE_COLS + 0.08)
        ax.set_ylim(config.TILE_ROWS + 0.28, -0.14)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(border)
        ax.set_title(label, color=fg, fontsize=10, fontweight="bold", pad=6)
        patches = []
        texts = []
        for idx in range(config.NUM_TILES):
            r, c = divmod(idx, config.TILE_COLS)
            rect = FancyBboxPatch(
                (c + 0.06, r + 0.08), 0.88, 0.84,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=cmap(norm(45.0)), edgecolor="#475569", linewidth=1.4,
            )
            ax.add_patch(rect)
            txt = ax.text(
                c + 0.5, r + 0.5, "", ha="center", va="center",
                fontsize=7.6, fontweight="bold", color="#0f172a",
            )
            patches.append(rect)
            texts.append(txt)
        return patches, texts

    base_patches, base_texts = setup_grid(ax_base_grid, "Baseline (Naive)")
    v3_patches, v3_texts = setup_grid(ax_v3_grid, "Smart v3 (Fault-Tolerant)")
    base_footer = ax_base_grid.text(
        config.TILE_COLS / 2.0, config.TILE_ROWS + 0.14, "", ha="center", va="center",
        fontsize=7.5, color=muted, family="monospace",
    )
    v3_footer = ax_v3_grid.text(
        config.TILE_COLS / 2.0, config.TILE_ROWS + 0.14, "", ha="center", va="center",
        fontsize=7.5, color=muted, family="monospace",
    )

    # Bottom charts: SoC & Effective Goodput
    for ax, ylabel, ylim, title in (
        (ax_soc, "Battery SoC (%)", (-5, 108), "Battery State of Charge & Eclipse Windows"),
        (ax_gp, "Goodput (kWh)", (0, 31.5), "Effective AI Goodput Race"),
    ):
        ax.set_xlim(0, t_all[-1])
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, color=fg, fontsize=8.8, fontweight="bold")
        ax.set_xlabel("Mission Time (min)", color=muted, fontsize=8.2)
        ax.set_title(title, color=fg, fontsize=9.6, fontweight="bold", loc="left", pad=4)
        ax.fill_between(
            t_all, 0, 1, where=base["eclipses"], color="#475569", alpha=0.25,
            transform=ax.get_xaxis_transform(), zorder=0,
        )
        ax.grid(True, linestyle="--", linewidth=0.5, color="#334155", alpha=0.7)
        ax.tick_params(colors=muted, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor(border)

    ax_soc.axhline(config.V3_ECLIPSE_FLOOR_SOC_PCT, color="#22c55e", ls=":", lw=1.0, alpha=0.8)
    ax_soc.axhline(config.MIN_SOC_PCT, color="#f59e0b", ls=":", lw=0.9, alpha=0.7)

    # Ghost full traces for context
    ax_soc.plot(t_all, base["socs_pct"], color="#ef4444", ls="--", lw=0.9, alpha=0.2)
    ax_soc.plot(t_all, v3["socs_pct"], color="#38bdf8", ls="-", lw=0.9, alpha=0.2)
    ax_gp.plot(t_all, base["cum_goodput_kwh"], color="#ef4444", ls="--", lw=0.9, alpha=0.2)
    ax_gp.plot(t_all, v3["cum_goodput_kwh"], color="#38bdf8", ls="-", lw=0.9, alpha=0.2)

    soc_base_line, = ax_soc.plot([], [], color="#ef4444", ls="--", lw=1.8, label="Baseline")
    soc_v3_line, = ax_soc.plot([], [], color="#38bdf8", ls="-", lw=2.2, label="Smart v3")
    soc_base_dot, = ax_soc.plot([], [], "o", color="#ef4444", ms=5.5)
    soc_v3_dot, = ax_soc.plot([], [], "o", color="#38bdf8", ms=5.5)
    ax_soc.legend(loc="lower left", fontsize=7.6, facecolor=bg, edgecolor=border, labelcolor=fg)

    gp_base_line, = ax_gp.plot([], [], color="#ef4444", ls="--", lw=1.8, label="Baseline")
    gp_v3_line, = ax_gp.plot([], [], color="#38bdf8", ls="-", lw=2.2, label="Smart v3")
    gp_base_dot, = ax_gp.plot([], [], "o", color="#ef4444", ms=5.5)
    gp_v3_dot, = ax_gp.plot([], [], "o", color="#38bdf8", ms=5.5)
    gp_delta_text = ax_gp.text(
        0.04, 0.90, "", transform=ax_gp.transAxes, fontsize=8.0,
        fontweight="bold", color="#38bdf8", family="monospace", va="top",
    )

    def _style_tiles(patches, texts, temps, powers_kw, healthy, faults_now):
        for i in range(config.NUM_TILES):
            rect = patches[i]
            txt = texts[i]
            if not healthy[i]:
                kind = faults_now.get(i, "off")
                if kind == "permanent":
                    rect.set_facecolor("#1e293b")
                    rect.set_edgecolor("#ef4444")
                    rect.set_linewidth(2.0)
                    txt.set_text(f"T{i}\nOFF\n{temps[i]:.0f}°C")
                    txt.set_color("#fca5a5")
                else:
                    rect.set_facecolor("#312e81")
                    rect.set_edgecolor("#a78bfa")
                    rect.set_linewidth(2.0)
                    txt.set_text(f"T{i}\nSEU\n{temps[i]:.0f}°C")
                    txt.set_color("#ddd6fe")
            else:
                tc = float(temps[i])
                pw = float(powers_kw[i]) * 1000.0
                rect.set_facecolor(cmap(norm(tc)))
                if tc > config.TEMP_MAX_C:
                    rect.set_edgecolor("#ef4444")
                    rect.set_linewidth(2.4)
                else:
                    rect.set_edgecolor("#475569")
                    rect.set_linewidth(1.1)
                txt.set_text(f"T{i}\n{tc:.1f}°C\n{pw:.0f}W")
                txt.set_color("#0f172a" if 34.0 <= tc <= 72.0 else "#ffffff")

    def update(frame_pos):
        i = frame_idxs[frame_pos]
        t_m = float(t_all[i])
        t_s = t_m * 60.0
        orbit_num = min(int(t_s // config.ORBIT_PERIOD_S) + 1, config.NUM_ORBITS)
        in_ecl = bool(base["eclipses"][i])

        clock_text.set_text(
            f"t = {t_m:5.1f} / {t_all[-1]:.0f} min   |   Orbit {orbit_num}/{config.NUM_ORBITS}   |   seed={seed}"
        )

        ang = _orbit_angle_rad(t_m)
        sat_dot.set_data([np.cos(ang)], [np.sin(ang)])
        sat_dot.set_markerfacecolor("#38bdf8" if in_ecl else "#fbbf24")
        phase_badge.set_text("ECLIPSE" if in_ecl else "SUNLIGHT")
        phase_badge.get_bbox_patch().set_facecolor("#64748b" if in_ecl else "#fbbf24")
        phase_badge.set_color("#ffffff" if in_ecl else "#0b1120")

        active_faults = {}
        active_labels = []
        for ev in faults:
            if ev.start_s <= t_s < ev.end_s:
                active_faults[ev.tile_idx] = ev.kind
                if ev.kind == "seu":
                    active_labels.append(f"SEU T{ev.tile_idx}")
                elif t_s - ev.start_s < 480:
                    active_labels.append(f"PERM FAIL T{ev.tile_idx}")
        if active_labels:
            fault_badge.set_text(" | ".join(active_labels))
            fault_badge.set_visible(True)
            fault_badge.get_bbox_patch().set_facecolor("#7c3aed" if "SEU" in active_labels[0] else "#991b1b")
        else:
            fault_badge.set_visible(False)

        _style_tiles(
            base_patches, base_texts,
            base["tile_temps_c"][i], base["tile_powers_kw"][i],
            base["healthy_log"][i], active_faults,
        )
        _style_tiles(
            v3_patches, v3_texts,
            v3["tile_temps_c"][i], v3["tile_powers_kw"][i],
            v3["healthy_log"][i], active_faults,
        )

        b_max = float(np.max(base["tile_temps_c"][i]))
        b_gp = float(base["cum_goodput_kwh"][i])
        v_max = float(np.max(v3["tile_temps_c"][i]))
        v_gp = float(v3["cum_goodput_kwh"][i])
        base_footer.set_text(
            f"Max {b_max:4.1f}°C | SoC {base['socs_pct'][i]:4.1f}% | {b_gp:5.2f} kWh"
        )
        v3_footer.set_text(
            f"Max {v_max:4.1f}°C | SoC {v3['socs_pct'][i]:4.1f}% | {v_gp:5.2f} kWh"
        )

        sl = slice(0, i + 1)
        soc_base_line.set_data(t_all[sl], base["socs_pct"][sl])
        soc_v3_line.set_data(t_all[sl], v3["socs_pct"][sl])
        soc_base_dot.set_data([t_m], [base["socs_pct"][i]])
        soc_v3_dot.set_data([t_m], [v3["socs_pct"][i]])

        gp_base_line.set_data(t_all[sl], base["cum_goodput_kwh"][sl])
        gp_v3_line.set_data(t_all[sl], v3["cum_goodput_kwh"][sl])
        gp_base_dot.set_data([t_m], [b_gp])
        gp_v3_dot.set_data([t_m], [v_gp])
        delta = v_gp - b_gp
        gp_delta_text.set_text(f"v3 {v_gp:.2f} vs Base {b_gp:.2f}\nΔ = {delta:+.2f} kWh")

        return [
            title_text, clock_text, sat_dot, phase_badge, fault_badge,
            base_footer, v3_footer, soc_base_line, soc_v3_line,
            soc_base_dot, soc_v3_dot, gp_base_line, gp_v3_line,
            gp_base_dot, gp_v3_dot, gp_delta_text,
            *base_patches, *base_texts, *v3_patches, *v3_texts,
        ]

    anim = FuncAnimation(fig, update, frames=len(frame_idxs), interval=1000 / fps, blit=False)
    anim.save(output_path, writer=PillowWriter(fps=fps), dpi=110)
    plt.close(fig)
    print(f"Saved animated GIF ({len(frame_idxs)} frames) to: {output_path}")


def _standalone_html_template(payload_json):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Orbital AI Thermal-Power Scheduler — Interactive Replay</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0b1120;
    --card: #111827;
    --border: #263246;
    --fg: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --bad: #ef4444;
    --ok: #22c55e;
    --warn: #f59e0b;
    --seu: #a78bfa;
  }}
  body.light {{
    color-scheme: light;
    --bg: #f1f5f9;
    --card: #ffffff;
    --border: #cbd5e1;
    --fg: #0f172a;
    --muted: #475569;
    --accent: #0284c7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 18px;
    background: var(--bg);
    color: var(--fg);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
  }}
  h1 {{ margin: 0; font-size: 18px; font-weight: 700; }}
  .sub {{ color: var(--muted); font-size: 12px; margin-top: 2px; }}
  .card {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px;
  }}
  .controls {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
  }}
  button, select {{
    background: var(--card); color: var(--fg); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer;
  }}
  select option {{
    background-color: var(--card); color: var(--fg);
  }}
  button.primary {{ background: var(--accent); color: #082f49; border-color: transparent; font-weight: 700; }}
  body.light button.primary {{ color: #ffffff; }}
  button:hover {{ border-color: var(--accent); }}
  .scrub {{ flex: 1 1 240px; accent-color: var(--accent); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums; }}
  .top-grid {{
    display: grid; grid-template-columns: 270px 1fr 1fr; gap: 12px;
  }}
  .charts-grid {{
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px;
  }}
  @media (max-width: 960px) {{
    .top-grid {{ grid-template-columns: 1fr; }}
    .charts-grid {{ grid-template-columns: 1fr; }}
  }}
  .panel-title {{
    display: flex; justify-content: space-between; align-items: center;
    font-weight: 700; font-size: 12px; margin-bottom: 8px;
  }}
  .tile-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }}
  .tile {{
    border-radius: 7px; padding: 8px 4px; text-align: center;
    border: 1.5px solid rgba(148,163,184,0.35);
    min-height: 68px; display: flex; flex-direction: column;
    justify-content: center; gap: 2px; transition: border-color 120ms;
  }}
  .tile .id {{ font-size: 11px; opacity: 0.85; font-weight: 700; }}
  .tile .temp {{ font-size: 14px; font-weight: 700; }}
  .tile .pwr {{ font-size: 11px; }}
  .tile.over {{ border-color: #ef4444; box-shadow: 0 0 0 1px #ef4444; }}
  .tile.perm {{ background: #1e293b !important; color: #fca5a5 !important; border-color: #ef4444; }}
  .tile.seu {{ background: #312e81 !important; color: #ddd6fe !important; border-color: #a78bfa; }}
  .stats {{
    display: flex; justify-content: space-between; gap: 8px;
    margin-top: 8px; font-size: 11.5px; color: var(--muted);
  }}
  .badge {{
    padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700;
  }}
  canvas {{ width: 100%; display: block; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px; color: var(--muted); margin-top: 6px; }}
  .swatch {{ display: inline-block; width: 10px; height: 3px; vertical-align: middle; margin-right: 4px; }}
  .jumps {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 11.5px; color: var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Orbital AI 8-Tile Thermal-Power Scheduler</h1>
      <div class="sub">Interactive 3-orbit replay · 500 km LEO · 8 × 1.0 kW panel · 3.5 kWh battery · 16 m² radiator</div>
    </div>
    <div style="display:flex; gap:8px; align-items:center;">
      <span id="phaseBadge" class="badge">SUNLIGHT</span>
      <span id="clock" class="mono" style="font-size:12px;">0.0 / 282.0 min</span>
      <button id="themeBtn" type="button">Light / Dark</button>
    </div>
  </header>

  <div class="card" style="display:flex; flex-direction:column; gap:8px;">
    <div class="controls">
      <button id="playBtn" class="primary" type="button">Pause</button>
      <button id="resetBtn" type="button">Reset</button>
      <select id="speedSel" title="Playback speed">
        <option value="0.5">0.5×</option>
        <option value="1" selected>1×</option>
        <option value="2">2×</option>
        <option value="4">4×</option>
      </select>
      <input id="scrub" class="scrub" type="range" min="0" value="0" />
      <label class="muted" style="font-size:12px; color:var(--muted);">
        Compare:
        <select id="cmpSel"></select>
      </label>
    </div>
    <div class="jumps" id="faultJumps">Jump to fault:</div>
  </div>

  <div class="top-grid">
    <div class="card">
      <div class="panel-title">
        <span>500 km LEO Orbit</span>
        <span id="orbitLbl" class="mono" style="color:var(--muted);">Orbit 1/3</span>
      </div>
      <canvas id="orbitCanvas" width="246" height="196"></canvas>
      <div id="faultBanner" class="mono" style="margin-top:6px; font-size:11px; color:var(--muted); min-height:16px;"></div>
    </div>

    <div class="card">
      <div class="panel-title">
        <span id="leftTitle">Baseline (Naive)</span>
        <span id="leftShutter" class="mono" style="color:var(--muted);">Shutters OPEN</span>
      </div>
      <div id="leftGrid" class="tile-grid"></div>
      <div id="leftStats" class="stats mono"></div>
    </div>

    <div class="card">
      <div class="panel-title">
        <span>Smart v3 (Fault-Tolerant)</span>
        <span id="rightShutter" class="mono" style="color:var(--muted);">Shutters OPEN</span>
      </div>
      <div id="rightGrid" class="tile-grid"></div>
      <div id="rightStats" class="stats mono"></div>
    </div>
  </div>

  <div class="charts-grid">
    <div class="card">
      <div class="panel-title"><span>Max Tile Temp (°C)</span><span class="mono" style="color:var(--bad);">85°C limit</span></div>
      <canvas id="tempChart" width="360" height="165"></canvas>
    </div>
    <div class="card">
      <div class="panel-title"><span>Battery SoC (%)</span><span class="mono" style="color:var(--ok);">30% floor</span></div>
      <canvas id="socChart" width="360" height="165"></canvas>
    </div>
    <div class="card">
      <div class="panel-title"><span>Effective Goodput (kWh)</span><span id="deltaGoodput" class="mono" style="color:var(--accent);">+0.00 kWh</span></div>
      <canvas id="gpChart" width="360" height="165"></canvas>
    </div>
  </div>
  <div class="legend">
    <span><span class="swatch" style="background:#ef4444;"></span>Baseline (Naive)</span>
    <span><span class="swatch" style="background:#64748b;"></span>Smart v1</span>
    <span><span class="swatch" style="background:#d97706;"></span>Smart v2</span>
    <span><span class="swatch" style="background:#38bdf8;"></span>Smart v3</span>
    <span><span class="swatch" style="background:#a78bfa;"></span>SEU (120 s reboot)</span>
    <span><span class="swatch" style="background:#991b1b;"></span>Permanent failure</span>
  </div>
</div>

<script>
const DATA = {payload_json};
const COLORS = {{
  "Baseline (Naive)": "#ef4444",
  "Smart v1": "#64748b",
  "Smart v2": "#d97706",
  "Smart v3": "#38bdf8",
}};

const N = DATA.timesMin.length;
let idx = 0;
let playing = true;
let speed = 1;
let lastTs = 0;
let accum = 0;
let leftPolicy = "Baseline (Naive)";

const scrub = document.getElementById("scrub");
scrub.max = String(N - 1);
const playBtn = document.getElementById("playBtn");
const cmpSel = document.getElementById("cmpSel");
DATA.policyOrder.filter(p => p !== "Smart v3").forEach(p => {{
  const opt = document.createElement("option");
  opt.value = p; opt.textContent = p;
  if (p === leftPolicy) opt.selected = true;
  cmpSel.appendChild(opt);
}});

const jumpWrap = document.getElementById("faultJumps");
DATA.faults.forEach(ev => {{
  const b = document.createElement("button");
  b.type = "button";
  const lbl = ev.kind === "permanent" ? `PERM T${{ev.tile}} (${{ev.startMin.toFixed(1)}}m)` : `SEU T${{ev.tile}} (${{ev.startMin.toFixed(1)}}m)`;
  b.textContent = lbl;
  b.onclick = () => {{
    let best = 0, bestD = 1e9;
    for (let i = 0; i < N; i++) {{
      const d = Math.abs(DATA.timesMin[i] - ev.startMin);
      if (d < bestD) {{ bestD = d; best = i; }}
    }}
    idx = best;
    render();
  }};
  jumpWrap.appendChild(b);
}});

function makeGrid(el) {{
  const cells = [];
  for (let i = 0; i < 8; i++) {{
    const d = document.createElement("div");
    d.className = "tile";
    d.innerHTML = `<div class="id">T${{i}} (${{Math.floor(i/4)}},${{i%4}})</div><div class="temp">--</div><div class="pwr">--</div>`;
    el.appendChild(d);
    cells.push(d);
  }}
  return cells;
}}
const leftCells = makeGrid(document.getElementById("leftGrid"));
const rightCells = makeGrid(document.getElementById("rightGrid"));

function tempColor(tc) {{
  const t = Math.max(0, Math.min(1, (tc - 22) / 66));
  // Blue -> Cream -> Amber -> Red
  const stops = [
    [0.0, [37, 99, 235]],
    [0.38, [125, 211, 252]],
    [0.58, [254, 240, 138]],
    [0.80, [249, 115, 22]],
    [1.0, [185, 28, 28]],
  ];
  for (let k = 0; k < stops.length - 1; k++) {{
    const [a, ca] = stops[k], [b, cb] = stops[k + 1];
    if (t >= a && t <= b) {{
      const u = (t - a) / (b - a);
      const r = Math.round(ca[0] + (cb[0] - ca[0]) * u);
      const g = Math.round(ca[1] + (cb[1] - ca[1]) * u);
      const bl = Math.round(ca[2] + (cb[2] - ca[2]) * u);
      const lum = 0.299 * r + 0.587 * g + 0.114 * bl;
      return [`rgb(${{r}},${{g}},${{bl}})`, lum > 145 ? "#0f172a" : "#ffffff"];
    }}
  }}
  return ["rgb(185,28,28)", "#ffffff"];
}}

function activeFaultMap(tMin) {{
  const m = {{}};
  for (const ev of DATA.faults) {{
    if (tMin >= ev.startMin && tMin < ev.endMin) m[ev.tile] = ev.kind;
  }}
  return m;
}}

function updateGrid(cells, pol, fMap, titleEl, shutterEl, statsEl, label) {{
  titleEl.textContent = label;
  shutterEl.textContent = pol.shutterClosed[idx] ? "Shutters CLOSED" : "Shutters OPEN";
  const temps = pol.tileTemps[idx];
  const pwrs = pol.tilePowersW[idx];
  const healthy = pol.healthy[idx];
  for (let i = 0; i < 8; i++) {{
    const c = cells[i];
    const t = temps[i], w = pwrs[i];
    c.className = "tile";
    if (!healthy[i]) {{
      const kind = fMap[i] || "perm";
      c.classList.add(kind === "seu" ? "seu" : "perm");
      c.children[1].textContent = kind === "seu" ? "SEU" : "OFF";
      c.children[2].textContent = `${{t.toFixed(1)}}°C`;
    }} else {{
      const [bg, fg] = tempColor(t);
      c.style.background = bg;
      c.style.color = fg;
      if (t > DATA.meta.tempMaxC) c.classList.add("over");
      c.children[1].textContent = `${{t.toFixed(1)}}°C`;
      c.children[2].textContent = `${{w}} W`;
    }}
  }}
  statsEl.innerHTML =
    `<span>Max <b>${{pol.maxTemp[idx].toFixed(1)}}°C</b></span>` +
    `<span>SoC <b>${{pol.soc[idx].toFixed(1)}}%</b></span>` +
    `<span>Goodput <b>${{pol.goodput[idx].toFixed(2)}} kWh</b></span>`;
}}

function drawOrbit(tMin, inEcl) {{
  const cv = document.getElementById("orbitCanvas");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height, cx = w * 0.44, cy = h * 0.5, R = 64, Re = 34;
  const isLight = document.body.classList.contains("light");
  ctx.clearRect(0, 0, w, h);

  // Eclipse sector matches the exact angular eclipse fraction of the orbit
  const P = DATA.meta.orbitPeriodMin, E = DATA.meta.eclipseDurationMin, S = P - E;
  const tin = tMin % P, eh = Math.PI * (E / P);
  ctx.fillStyle = isLight ? "rgba(15,23,42,0.16)" : "rgba(2,6,23,0.72)";
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.arc(cx, cy, R + 7, -eh, eh); ctx.closePath(); ctx.fill();
  ctx.fillStyle = isLight ? "#475569" : "#94a3b8";
  ctx.font = "bold 10px sans-serif";
  ctx.fillText("ECLIPSE", cx + 44, cy - 52);

  // Sun arrows
  ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 1.4;
  for (const dy of [-40, -18, 0, 18, 40]) {{
    ctx.beginPath(); ctx.moveTo(8, cy + dy); ctx.lineTo(30, cy + dy); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(26, cy + dy - 3); ctx.lineTo(31, cy + dy); ctx.lineTo(26, cy + dy + 3); ctx.stroke();
  }}
  ctx.fillStyle = "#f59e0b"; ctx.fillText("SUN", 8, cy - 52);

  // Orbit ring
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = isLight ? "#64748b" : "#475569";
  ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
  ctx.setLineDash([]);

  // Earth
  ctx.beginPath(); ctx.arc(cx, cy, Re, Math.PI / 2, Math.PI * 1.5); ctx.fillStyle = "#0ea5e9"; ctx.fill();
  ctx.beginPath(); ctx.arc(cx, cy, Re, -Math.PI / 2, Math.PI / 2); ctx.fillStyle = "#0f172a"; ctx.fill();
  ctx.fillStyle = "#e0f2fe"; ctx.font = "bold 10px sans-serif"; ctx.textAlign = "center";
  ctx.fillText("Earth", cx, cy + 3); ctx.textAlign = "left";

  // Angle matches animation.py
  const ang = tin < S ? eh + (tin / S) * (2 * Math.PI - 2 * eh) : -eh + ((tin - S) / E) * (2 * eh);
  const sx = cx + R * Math.cos(ang), sy = cy - R * Math.sin(ang);

  ctx.beginPath(); ctx.arc(sx, sy, 8, 0, Math.PI * 2);
  ctx.fillStyle = inEcl ? "#38bdf8" : "#fbbf24"; ctx.fill();
  ctx.lineWidth = 2; ctx.strokeStyle = isLight ? "#0f172a" : "#ffffff"; ctx.stroke();
}}

function drawSeriesChart(canvasId, key, yMin, yMax, refLines) {{
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, pl = 34, pr = 8, pt = 8, pb = 22;
  const cw = W - pl - pr, ch = H - pt - pb;
  const isLight = document.body.classList.contains("light");
  const maxT = DATA.meta.totalTimeMin;
  const xOf = t => pl + (t / maxT) * cw;
  const yOf = v => pt + (1 - (v - yMin) / (yMax - yMin)) * ch;

  ctx.clearRect(0, 0, W, H);

  // Eclipse shading
  ctx.fillStyle = isLight ? "rgba(100,116,139,0.16)" : "rgba(148,163,184,0.14)";
  let inRun = false, runStart = 0;
  for (let i = 0; i < N; i++) {{
    if (DATA.eclipse[i] && !inRun) {{ inRun = true; runStart = DATA.timesMin[i]; }}
    if ((!DATA.eclipse[i] || i === N - 1) && inRun) {{
      const x1 = xOf(runStart), x2 = xOf(DATA.timesMin[i]);
      ctx.fillRect(x1, pt, Math.max(1, x2 - x1), ch);
      inRun = false;
    }}
  }}

  // Grid & y ticks
  ctx.strokeStyle = isLight ? "#e2e8f0" : "#1e293b";
  ctx.fillStyle = isLight ? "#475569" : "#94a3b8";
  ctx.font = "10px ui-monospace, monospace";
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {{
    const v = yMin + (g / 4) * (yMax - yMin);
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(pl, y); ctx.lineTo(W - pr, y); ctx.stroke();
    ctx.fillText(Math.round(v), 4, y + 3);
  }}
  ctx.fillText("0m", pl, H - 6);
  ctx.fillText(`${{Math.round(maxT/2)}}m`, pl + cw/2 - 12, H - 6);
  ctx.fillText(`${{Math.round(maxT)}}m`, W - pr - 24, H - 6);

  // Reference lines
  for (const [val, col] of refLines) {{
    ctx.setLineDash([3, 3]); ctx.strokeStyle = col; ctx.lineWidth = 1.1;
    ctx.beginPath(); ctx.moveTo(pl, yOf(val)); ctx.lineTo(W - pr, yOf(val)); ctx.stroke();
  }}
  ctx.setLineDash([]);

  // Fault verticals
  for (const ev of DATA.faults) {{
    ctx.strokeStyle = ev.kind === "permanent" ? "rgba(185,28,28,0.65)" : "rgba(167,139,250,0.55)";
    ctx.lineWidth = ev.kind === "permanent" ? 1.3 : 1.0;
    ctx.beginPath(); ctx.moveTo(xOf(ev.startMin), pt); ctx.lineTo(xOf(ev.startMin), pt + ch); ctx.stroke();
  }}

  // Series (ghost + played)
  for (const name of DATA.policyOrder) {{
    const arr = DATA.policies[name][key];
    ctx.strokeStyle = COLORS[name];
    ctx.lineWidth = name === "Smart v3" ? 2.1 : 1.3;
    ctx.globalAlpha = 0.22;
    ctx.beginPath();
    for (let i = 0; i < N; i++) {{
      if (i === 0) ctx.moveTo(xOf(DATA.timesMin[i]), yOf(arr[i]));
      else ctx.lineTo(xOf(DATA.timesMin[i]), yOf(arr[i]));
    }}
    ctx.stroke();

    ctx.globalAlpha = 1.0;
    if (name === "Baseline (Naive)") ctx.setLineDash([4, 3]);
    else if (name === "Smart v1") ctx.setLineDash([6, 2, 1.5, 2]);
    else ctx.setLineDash([]);
    ctx.beginPath();
    for (let i = 0; i <= idx; i++) {{
      if (i === 0) ctx.moveTo(xOf(DATA.timesMin[i]), yOf(arr[i]));
      else ctx.lineTo(xOf(DATA.timesMin[i]), yOf(arr[i]));
    }}
    ctx.stroke();
    ctx.setLineDash([]);
  }}

  // Playhead
  const px = xOf(DATA.timesMin[idx]);
  ctx.strokeStyle = isLight ? "#0f172a" : "#ffffff";
  ctx.lineWidth = 1.0;
  ctx.beginPath(); ctx.moveTo(px, pt); ctx.lineTo(px, pt + ch); ctx.stroke();
}}

function render() {{
  const tMin = DATA.timesMin[idx];
  const inEcl = !!DATA.eclipse[idx];
  const orbitNum = Math.min(Math.floor(tMin / DATA.meta.orbitPeriodMin) + 1, DATA.meta.numOrbits);
  document.getElementById("clock").textContent = `${{tMin.toFixed(1)}} / ${{DATA.meta.totalTimeMin.toFixed(0)}} min`;
  document.getElementById("orbitLbl").textContent = `Orbit ${{orbitNum}}/${{DATA.meta.numOrbits}}`;
  const pb = document.getElementById("phaseBadge");
  pb.textContent = inEcl ? "ECLIPSE" : "SUNLIGHT";
  pb.style.background = inEcl ? "#475569" : "#fbbf24";
  pb.style.color = inEcl ? "#ffffff" : "#0f172a";
  scrub.value = String(idx);

  const fMap = activeFaultMap(tMin);
  const activeMsgs = DATA.faults
    .filter(ev => tMin >= ev.startMin && tMin < ev.endMin)
    .map(ev => ev.kind === "permanent" ? `PERM FAIL: Tile ${{ev.tile}} offline` : `SEU REBOOT: Tile ${{ev.tile}}`);
  document.getElementById("faultBanner").textContent = activeMsgs.length ? activeMsgs.join(" · ") : "Nominal array (all scheduled tiles active)";

  drawOrbit(tMin, inEcl);
  updateGrid(leftCells, DATA.policies[leftPolicy], fMap,
    document.getElementById("leftTitle"), document.getElementById("leftShutter"),
    document.getElementById("leftStats"), leftPolicy);
  updateGrid(rightCells, DATA.policies["Smart v3"], fMap,
    {{ textContent: "" }}, document.getElementById("rightShutter"),
    document.getElementById("rightStats"), "Smart v3");

  const dGp = DATA.policies["Smart v3"].goodput[idx] - DATA.policies[leftPolicy].goodput[idx];
  document.getElementById("deltaGoodput").textContent = `${{dGp >= 0 ? "+" : ""}}${{dGp.toFixed(2)}} kWh vs ${{leftPolicy.replace(" (Naive)", "")}}`;

  drawSeriesChart("tempChart", "maxTemp", 20, 95, [[85, "#ef4444"]]);
  drawSeriesChart("socChart", "soc", -5, 108, [[30, "#22c55e"], [20, "#f59e0b"]]);
  drawSeriesChart("gpChart", "goodput", 0, 31, []);
}}

function tick(ts) {{
  if (!lastTs) lastTs = ts;
  const dt = (ts - lastTs) / 1000;
  lastTs = ts;
  if (playing) {{
    accum += dt * 18 * speed;
    if (accum >= 1) {{
      const step = Math.floor(accum);
      accum -= step;
      idx = (idx + step) % N;
      render();
    }}
  }}
  requestAnimationFrame(tick);
}}

playBtn.onclick = () => {{ playing = !playing; playBtn.textContent = playing ? "Pause" : "Play"; }};
document.getElementById("resetBtn").onclick = () => {{ idx = 0; render(); }};
document.getElementById("speedSel").onchange = e => {{ speed = parseFloat(e.target.value); }};
cmpSel.onchange = e => {{ leftPolicy = e.target.value; render(); }};
scrub.oninput = e => {{ idx = parseInt(e.target.value, 10); render(); }};
document.getElementById("themeBtn").onclick = () => {{ document.body.classList.toggle("light"); render(); }};

render();
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def export_interactive_html(
    results,
    faults,
    output_path="interactive_demo.html",
    seed=config.FAULT_SEED,
    stride=3,
):
    """Write a self-contained offline HTML5 interactive replay of the benchmark."""
    payload = build_playback_payload(results, faults, seed=seed, stride=stride)
    payload_json = json.dumps(payload, separators=(",", ":"))
    html = _standalone_html_template(payload_json)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"Saved interactive HTML replay to: {output_path}")
    return payload
