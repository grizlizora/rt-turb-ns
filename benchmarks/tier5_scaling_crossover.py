"""Root re-export for Tier 5 scaling & crossover benchmarks."""

from rt_turb_ns.benchmarks.tier5_scaling_crossover import (
    adaptive_knee_horizon,
    blue_tau_separable,
    run_tier5_scaling_crossover,
)

__all__ = ["adaptive_knee_horizon", "blue_tau_separable", "run_tier5_scaling_crossover"]
