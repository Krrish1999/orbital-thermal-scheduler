"""Orbital eclipse geometry, radiator balance, and panel conduction helpers."""

import numpy as np

from . import config


def build_panel_adjacency(rows=config.TILE_ROWS, cols=config.TILE_COLS):
    """Build a symmetric orthogonal adjacency matrix for the tile grid."""
    n = rows * cols
    adj = np.zeros((n, n), dtype=float)
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    adj[idx, nr * cols + nc] = 1.0
    return adj


PANEL_ADJ = build_panel_adjacency()
PANEL_DEGREE = np.sum(PANEL_ADJ, axis=1)


def get_orbit_state(t_sec):
    """Return (in_eclipse, seconds_until_eclipse)."""
    t_in_orbit = t_sec % config.ORBIT_PERIOD_S
    sunlit_duration = config.ORBIT_PERIOD_S - config.ECLIPSE_DURATION_S
    if t_in_orbit >= sunlit_duration:
        return True, 0.0
    return False, sunlit_duration - t_in_orbit


def get_eclipse_timing(t_sec):
    """Return (in_eclipse, seconds_until_eclipse, seconds_left_in_eclipse)."""
    t_in_orbit = t_sec % config.ORBIT_PERIOD_S
    sunlit_duration = config.ORBIT_PERIOD_S - config.ECLIPSE_DURATION_S
    if t_in_orbit >= sunlit_duration:
        return True, 0.0, config.ORBIT_PERIOD_S - t_in_orbit
    return False, sunlit_duration - t_in_orbit, 0.0


def equilibrium_compute_w(
    target_temp_c,
    ext_flux_w_m2,
    area_m2=config.RADIATOR_AREA_M2,
    shutter_factor=1.0,
):
    """Steady-state compute power (W) that holds target_temp_c under given flux."""
    t_ref_k = target_temp_c + 273.15
    p_rad_w = (
        config.EMISSIVITY
        * config.SIGMA
        * area_m2
        * shutter_factor
        * (t_ref_k**4 - config.T_SPACE_K**4)
    )
    p_ext_w = ext_flux_w_m2 * area_m2 * shutter_factor
    return p_rad_w - p_ext_w


def tile_conduction_in_w(temps_k):
    """Net conductive heat flow (W) entering each tile from adjacent tiles."""
    return config.TILE_COUPLING_W_K * (PANEL_ADJ @ temps_k - PANEL_DEGREE * temps_k)
