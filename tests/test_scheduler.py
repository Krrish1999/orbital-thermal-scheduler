"""Unit tests for physics conservation, fault injection, and scheduler invariants."""

import unittest
import numpy as np

from orbital_scheduler import (
    config,
    generate_fault_schedule,
    get_eclipse_timing,
    get_healthy_mask,
    get_orbit_state,
    run_simulation,
    run_v3_benchmark,
    smart_scheduler_v2,
    verify_simulation_results,
)
from orbital_scheduler.physics import PANEL_ADJ, tile_conduction_in_w


class OrbitalSchedulerTests(unittest.TestCase):
    def test_orbit_timing_helpers(self):
        self.assertEqual(get_orbit_state(0), (False, config.ORBIT_PERIOD_S - config.ECLIPSE_DURATION_S))
        in_ecl, t_to, t_left = get_eclipse_timing(config.ORBIT_PERIOD_S - config.ECLIPSE_DURATION_S)
        self.assertTrue(in_ecl)
        self.assertEqual(t_to, 0.0)
        self.assertEqual(t_left, config.ECLIPSE_DURATION_S)

    def test_conduction_is_zero_sum_and_symmetric(self):
        self.assertTrue(np.array_equal(PANEL_ADJ, PANEL_ADJ.T))
        temps_k = np.linspace(290.0, 360.0, config.NUM_TILES)
        cond_w = tile_conduction_in_w(temps_k)
        self.assertAlmostEqual(float(np.sum(cond_w)), 0.0, places=10)

    def test_fault_schedule_is_deterministic_and_valid(self):
        f1 = generate_fault_schedule(seed=42)
        f2 = generate_fault_schedule(seed=42)
        self.assertEqual(f1, f2)
        self.assertEqual(len(f1), config.NUM_SEU_EVENTS + 1)
        perm = [f for f in f1 if f.kind == "permanent"]
        seus = [f for f in f1 if f.kind == "seu"]
        self.assertEqual(len(perm), 1)
        self.assertEqual(len(seus), config.NUM_SEU_EVENTS)
        self.assertTrue(config.ORBIT_PERIOD_S <= perm[0].start_s < 2 * config.ORBIT_PERIOD_S)
        self.assertFalse(get_healthy_mask(perm[0].start_s, f1)[perm[0].tile_idx])
        for ev in seus:
            self.assertEqual(ev.end_s - ev.start_s, config.SEU_DURATION_S)

    def test_legacy_single_node_v2_result_preserved(self):
        _, _, _, _, _, metrics = run_simulation(smart_scheduler_v2)
        self.assertEqual(metrics["overheat_min"], 0.0)
        self.assertEqual(metrics["blackout_min"], 0.0)
        self.assertAlmostEqual(metrics["min_soc_pct"], 30.0, places=6)
        self.assertAlmostEqual(metrics["total_compute_kwh"], 29.396021837377575, places=6)

    def test_v3_benchmark_invariants_and_goodput(self):
        faults, results = run_v3_benchmark(seed=42, legacy_sensor="max")
        verify_simulation_results(results)
        self.assertEqual(len(faults), 4)
        base = results["Baseline (Naive)"]["metrics"]
        v3 = results["Smart v3"]["metrics"]
        self.assertGreater(base["blackout_min"], 20.0)
        self.assertGreater(base["overheat_min"], 60.0)
        self.assertEqual(v3["rollback_loss_kwh"], 0.0)
        self.assertEqual(v3["thermal_loss_kwh"], 0.0)
        self.assertGreater(v3["effective_goodput_kwh"], base["effective_goodput_kwh"])

    def test_v3_holds_targets_across_multiple_seeds(self):
        for seed in (0, 7, 42, 123):
            _, results = run_v3_benchmark(seed=seed)
            verify_simulation_results(results)

    def test_neighbor_load_redistribution_after_permanent_failure(self):
        faults, results = run_v3_benchmark(seed=42)
        perm = next(ev for ev in faults if ev.kind == "permanent")
        v3 = results["Smart v3"]
        # Orbit 3 sunlit window well after permanent failure on Tile 0 (0,0)
        mask = (v3["times_min"] >= 210.0) & (v3["times_min"] <= 230.0)
        mean_p = np.mean(v3["tile_powers_kw"][mask], axis=0) * 1000.0
        self.assertEqual(perm.tile_idx, 0)
        self.assertEqual(mean_p[0], 0.0)
        # Direct neighbors of Tile 0 (Tiles 1 and 4) carry more load than far corner Tile 7.
        self.assertGreater(mean_p[1], mean_p[7])
        self.assertGreater(mean_p[4], mean_p[7])


if __name__ == "__main__":
    unittest.main()
