"""Orbital AI Thermal-Power Scheduler Simulator package."""

from . import config
from .animation import build_playback_payload, export_interactive_html, render_animation_gif
from .faults import FaultEvent, generate_fault_schedule, get_healthy_mask
from .metrics import print_comparison_table, print_fault_timeline, verify_simulation_results
from .physics import get_eclipse_timing, get_orbit_state
from .plotting import plot_results_v3
from .schedulers import (
    baseline_scheduler,
    smart_scheduler,
    smart_scheduler_v2,
    smart_scheduler_v3,
)
from .simulation import (
    BENCHMARK_POLICIES,
    SchedulerPolicy,
    run_simulation,
    run_simulation_8tile,
    run_v3_benchmark,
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
