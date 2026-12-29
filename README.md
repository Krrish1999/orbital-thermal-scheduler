# orbital-thermal-scheduler

A small Python simulator comparing four power/thermal scheduling strategies on an 8 kW, 8-tile AI compute panel in Low-Earth Orbit (500 km LEO).

On a 94-minute orbit you get roughly 35 minutes of eclipse with zero solar input, a small battery, a mass-limited radiator pointing at deep space, and occasional radiation upsets. Running flat out cooks the silicon above 85°C, drains the battery to 0% in shadow, and loses training progress to uncheckpointed resets. On the other hand, playing it too safe leaves most of the hardware idle. This repo benchmarks a naive baseline against three progressively smarter schedulers on the same orbit and fault timeline.

![8-tile benchmark animation](simulation_animation_v3.gif)

Static 4-panel summary (with the full 8-tile heatmap): [`simulation_results_v3.png`](simulation_results_v3.png) · Offline interactive replay: [`interactive_demo.html`](interactive_demo.html)

## Quick start

```bash
pip install -r requirements.txt
python orbital_thermal_scheduler.py
```

By default it runs 3 orbits (4.7 hours) with `--seed 42` and `--sensor max`, verifies energy/thermal conservation and safety checks, prints the comparison table, and writes `simulation_results_v3.png`.

Useful flags:

```bash
python orbital_thermal_scheduler.py --seed 7              # try another radiation fault timeline
python orbital_thermal_scheduler.py --sensor mean         # feed legacy v1/v2 mean temp instead of max
python orbital_thermal_scheduler.py --animate             # also write GIF + interactive HTML replay
python orbital_thermal_scheduler.py --no-plot             # console table only
python -m unittest discover -s tests                      # run the unit tests
```

## What's in the model

The satellite is modeled as a `2×4` panel of eight `1.0 kW` compute tiles sharing a `10.5 kW` solar array, a `3.5 kWh` battery (starting at 90% SoC), and a `16 m²` radiator (`ε = 0.85`, `135 kJ/K` total thermal mass):

- Each tile tracks its own temperature `T_i(t)` with Stefan-Boltzmann radiative cooling, sunlight/eclipse external flux (`350 / 150 W/m²`), shutter attenuation (`0.35×` when closed), and `10 W/K` conduction to orthogonal neighbors. Conduction is zero-sum across the panel.
- All four schedulers see the exact same seeded radiation faults (`seed=42`): three 120-second transient SEUs (`Tile 1` at `34.7 min`, `Tile 5` at `124.8 min`, `Tile 3` at `234.8 min`) and one permanent failure (`Tile 0` at `161.2 min`, during Orbit 2 eclipse).
- Alongside raw compute (`kWh`), the benchmark tracks **effective AI goodput**: raw compute minus a 35% throttling/error penalty on any tile above 85°C and rollback loss from unsaved work since the last checkpoint. Baseline/v1/v2 checkpoint every 10 minutes (with pre-eclipse flushes on v1/v2); v3 uses per-tile fault-isolated checkpointing.

To keep the comparison fair, `Baseline`, `Smart v1`, and `Smart v2` are fed `max(healthy tile temps)` by default instead of the array average. If you switch to `--sensor mean`, the cold dead tile pulls the average down and pushes v2 past 85°C.

## Schedulers

- **Baseline (Naive):** asks for 100% power on every online tile until the battery hits 0% in eclipse.
- **Smart v1:** 5-minute pre-eclipse ramp-down to `3.5 kW`, closed-shutter `1.4 kW` keep-warm load in eclipse, and stepped throttling in sunlight (`76°C` / `82°C`).
- **Smart v2:** dynamic eclipse budget draining smoothly to a 30% SoC floor at sunrise (front-loaded while tiles are hot), shutters left open in shadow above 15°C to pre-cool before sunrise, and continuous proportional + feedforward control at `83.5°C`.
- **Smart v3:** extends v2 per tile. Each online tile gets its own Stefan-Boltzmann + neighbor-conduction feedforward cap (plus a one-step discrete ceiling guard at `84.5°C`). When a tile drops offline for an SEU or fails permanently, its headroom shifts immediately to the remaining online tiles—tiles next to dead `Tile 0` dump heat into its cold radiator and run hotter workloads while far-corner tiles throttle slightly to stay below `83.5°C`.

## Benchmark results (`seed=42`)

| Metric | Baseline (Naive) | Smart v1 | Smart v2 | Smart v3 |
| :--- | :---: | :---: | :---: | :---: |
| Peak Tile Temp (°C) | 90.1 | 82.1 | 84.5 | 83.5 |
| Time Any Tile > 85°C (min) | 85.7 | 0.0 | 0.0 | 0.0 |
| Min Tile Temp (°C) | 27.3 | 44.2 | 23.2 | 23.7 |
| Avg Sunrise Temp (°C) | 42.6 | 55.5 | 37.1 | 37.2 |
| Min Battery SoC (%) | 0.0 | 76.7 | 30.0 | 30.0 |
| Total Blackout Time (min) | 29.0 | 0.0 | 0.0 | 0.0 |
| Raw AI Compute (kWh) | 31.98 | 21.65 | 28.51 | 28.66 |
| Thermal Throttle Loss (kWh) | 3.28 | 0.00 | 0.00 | 0.00 |
| Rollback Loss (kWh) | 3.61 | 1.55 | 1.79 | 0.00 |
| Effective AI Goodput (kWh) | 25.09 | 20.10 | 26.71 | 28.66 |
| % Goodput vs. Baseline | +0.0% | -19.9% | +6.5% | +14.2% |

In Orbit 3 sunlight (`210–230 min`), failed corner `Tile 0` sits around `50°C` and acts as a passive sink. Under Smart v3, adjacent `Tile 1` (`75°C`), `Tile 4` (`74°C`), and `Tile 5` (`79°C`) run at the full `1000 W` cap while distant corner `Tile 7` (`82°C`) trims back to `931 W`.

## Project layout

```text
orbital_thermal_scheduler/
├── orbital_scheduler/
│   ├── config.py        # Orbit, panel, thermal, controller, and fault constants
│   ├── physics.py       # Eclipse timing, radiator equilibrium, panel conduction
│   ├── faults.py        # Seeded SEU + permanent failure schedule generator
│   ├── schedulers.py    # Baseline, Smart v1, Smart v2, Smart v3
│   ├── simulation.py    # 8-tile fault-aware engine + legacy single-node runner
│   ├── metrics.py       # Conservation checks, fault timeline, comparison table
│   ├── plotting.py      # 4-panel chart (temps, SoC, goodput, tile heatmap)
│   └── animation.py     # Animated GIF + self-contained interactive HTML replay
├── tests/
│   └── test_scheduler.py
├── orbital_thermal_scheduler.py   # CLI entrypoint and compatibility re-exports
├── simulation_animation_v3.gif    # Animated orbit + tile-array replay (--animate)
├── simulation_results_v3.png      # Static 4-panel benchmark chart
├── interactive_demo.html          # Offline browser replay (--animate)
├── requirements.txt
└── README.md
```

All simulation constants live in `orbital_scheduler/config.py`. For example, set `V2_FRONTLOAD_BASE = 1.0` and `V2_FRONTLOAD_SLOPE = 0.0` (or the `V3_` equivalents) for flat constant-wattage eclipse draw, or change `V2_CHECKPOINT_WINDOW_S = 300` to restore a 5-minute pre-eclipse ramp-down.

## Assumptions and limitations

This is a first-order systems model, not a flight thermal deck:

- Each tile is a single lumped thermal node integrated with explicit Euler (`DT_S = 10 s`). That is plenty stable for `10 W/K` panel coupling, but if you crank coupling way up you should drop `DT_S`.
- Solar flux, Earth albedo/IR, and eclipse duration are held constant across orbits (no beta-angle drift, attitude slews, or solar array degradation).
- Battery charge/discharge efficiency is assumed ideal (100% round-trip), and no bus/avionics hotel load is split out from `MAX_COMPUTE_W`.
- **Checkpoint overhead (`0.00 kWh` rollback on v3):** Saving checkpoints isn't free in production. Smart v3 currently assumes lightweight async checkpointing with negligible I/O, pause, and peer-replication overhead, so a single-tile crash only loses that tile's compute during its reboot/outage. Modeling real checkpoint write/transfer energy, pause windows, and bursty LLM prefill/decode power spikes is next on the roadmap.
- Every run asserts electrical, thermal, conduction, and goodput conservation residuals `< 1e-9` so changes to the physics cannot silently leak energy.
