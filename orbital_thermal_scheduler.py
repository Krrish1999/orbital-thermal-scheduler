"""CLI entrypoint for the 8-tile orbital AI thermal-power benchmark.

Run with defaults:
    python orbital_thermal_scheduler.py

Optional flags:
    python orbital_thermal_scheduler.py --seed 7 --sensor mean --no-plot
"""

import argparse

from orbital_scheduler import (
    BENCHMARK_POLICIES,
    FaultEvent,
    SchedulerPolicy,
    baseline_scheduler,
    build_playback_payload,
    config,
    export_interactive_html,
    generate_fault_schedule,
    get_eclipse_timing,
    get_healthy_mask,
    get_orbit_state,
    plot_results_v3,
    print_comparison_table,
    print_fault_timeline,
    render_animation_gif,
    run_simulation,
    run_simulation_8tile,
    run_v3_benchmark,
    smart_scheduler,
    smart_scheduler_v2,
    smart_scheduler_v3,
    verify_simulation_results,
)

__all__ = [
    "config",
    "FaultEvent",
    "SchedulerPolicy",
    "BENCHMARK_POLICIES",
    "generate_fault_schedule",
    "get_healthy_mask",
    "get_orbit_state",
    "get_eclipse_timing",
    "baseline_scheduler",
    "smart_scheduler",
    "smart_scheduler_v2",
    "smart_scheduler_v3",
    "run_simulation",
    "run_simulation_8tile",
    "run_v3_benchmark",
    "verify_simulation_results",
    "print_fault_timeline",
    "print_comparison_table",
    "plot_results_v3",
    "build_playback_payload",
    "render_animation_gif",
    "export_interactive_html",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark Baseline, Smart v1, Smart v2, and Smart v3 on an 8-tile LEO AI node."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.FAULT_SEED,
        help=f"RNG seed for radiation fault injection (default: {config.FAULT_SEED}).",
    )
    parser.add_argument(
        "--sensor",
        choices=("max", "mean"),
        default="max",
        help="Temperature reading fed to legacy v1/v2 schedulers (default: max).",
    )
    parser.add_argument(
        "--output",
        default="simulation_results_v3.png",
        help="Path for the saved 4-panel chart.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip rendering the static PNG chart.",
    )
    parser.add_argument(
        "--animate",
        action="store_true",
        help="Also export an animated GIF and interactive HTML replay.",
    )
    parser.add_argument(
        "--gif-output",
        default="simulation_animation_v3.gif",
        help="Output path for the animated GIF (used with --animate).",
    )
    parser.add_argument(
        "--html-output",
        default="interactive_demo.html",
        help="Output path for the interactive HTML replay (used with --animate).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    faults, results = run_v3_benchmark(seed=args.seed, legacy_sensor=args.sensor)
    verify_simulation_results(results)
    print_fault_timeline(faults, seed=args.seed)
    print_comparison_table(results)

    v3_m = results["Smart v3"]["metrics"]
    base_m = results["Baseline (Naive)"]["metrics"]
    v2_m = results["Smart v2"]["metrics"]
    gain_vs_base = v3_m["effective_goodput_kwh"] - base_m["effective_goodput_kwh"]
    gain_pct = (gain_vs_base / base_m["effective_goodput_kwh"]) * 100.0
    gain_vs_v2 = v3_m["effective_goodput_kwh"] - v2_m["effective_goodput_kwh"]
    print(
        f"\nALL INVARIANTS PASSED | "
        f"Smart v3 vs Baseline: +{gain_vs_base:.2f} kWh (+{gain_pct:.1f}%) | "
        f"vs Smart v2: +{gain_vs_v2:.2f} kWh"
    )

    if not args.no_plot:
        plot_results_v3(results, faults, output_path=args.output, seed=args.seed)
    if args.animate:
        render_animation_gif(results, faults, output_path=args.gif_output, seed=args.seed)
        export_interactive_html(results, faults, output_path=args.html_output, seed=args.seed)


if __name__ == "__main__":
    main()
