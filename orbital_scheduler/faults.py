"""Deterministic space radiation fault injection for the 8-tile array."""

from dataclasses import dataclass
import numpy as np

from . import config


@dataclass(frozen=True)
class FaultEvent:
    kind: str       # "seu" or "permanent"
    tile_idx: int
    start_s: int    # Inclusive
    end_s: int      # Exclusive; TOTAL_TIME_S for permanent failures


def generate_fault_schedule(seed=config.FAULT_SEED):
    """
    Generate a reproducible fault timeline over the 3-orbit run:
      - 1 permanent single-tile failure in the middle of Orbit 2
      - 3 transient SEUs, each forcing a 120 s reboot at 0 W
    """
    rng = np.random.default_rng(seed)
    total_s = int(config.TOTAL_TIME_S)
    dt = config.DT_S

    perm_tile = int(rng.integers(0, config.NUM_TILES))
    perm_min_s = config.ORBIT_PERIOD_S + 600
    perm_max_s = 2 * config.ORBIT_PERIOD_S - 600
    perm_start_s = int((rng.integers(perm_min_s, perm_max_s) // dt) * dt)

    faults = [
        FaultEvent(
            kind="permanent",
            tile_idx=perm_tile,
            start_s=perm_start_s,
            end_s=total_s,
        )
    ]

    seu_starts = []
    attempts = 0
    while len(seu_starts) < config.NUM_SEU_EVENTS and attempts < 500:
        attempts += 1
        tile = int(rng.integers(0, config.NUM_TILES))
        start_s = int((rng.integers(600, total_s - 600) // dt) * dt)

        # Avoid injecting a transient glitch into an already dead tile.
        if tile == perm_tile and start_s + config.SEU_DURATION_S >= perm_start_s:
            continue
        # Keep events spaced apart so each reboot stands out clearly.
        if any(abs(start_s - prev_s) < 600 for prev_s in seu_starts):
            continue

        seu_starts.append(start_s)
        faults.append(
            FaultEvent(
                kind="seu",
                tile_idx=tile,
                start_s=start_s,
                end_s=start_s + config.SEU_DURATION_S,
            )
        )

    if len(seu_starts) < config.NUM_SEU_EVENTS:
        raise RuntimeError(f"Could not place {config.NUM_SEU_EVENTS} SEU events.")

    faults.sort(key=lambda ev: (ev.start_s, ev.tile_idx))
    return faults


def get_healthy_mask(t_sec, faults):
    """Boolean mask of online tiles at time t_sec."""
    healthy = np.ones(config.NUM_TILES, dtype=bool)
    for ev in faults:
        if ev.start_s <= t_sec < ev.end_s:
            healthy[ev.tile_idx] = False
    return healthy
