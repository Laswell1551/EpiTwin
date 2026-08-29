"""Numerical property checks for calibrated-terminal-critic bounds."""

from __future__ import annotations

import numpy as np


def main() -> None:
    rng = np.random.default_rng(20260719)
    trials = 100_000
    max_point_slack = -np.inf
    max_upper_slack = -np.inf
    safe_checks = 0
    for _ in range(trials):
        candidates = int(rng.integers(2, 16))
        gamma = float(rng.uniform(0.1, 1.0))
        cost = rng.uniform(0.0, 0.3, size=candidates)
        value = rng.normal(0.0, 1.0, size=candidates)
        radius = rng.uniform(1e-4, 0.5, size=candidates)
        error = rng.uniform(-1.0, 1.0, size=candidates) * radius
        estimate = value + error
        objective = cost + gamma * value

        optimum = int(np.argmin(objective))
        point = int(np.argmin(cost + gamma * estimate))
        point_bound = 2.0 * gamma * float(np.max(radius))
        max_point_slack = max(
            max_point_slack,
            float(objective[point] - objective[optimum] - point_bound),
        )
        assert objective[point] - objective[optimum] <= point_bound + 1e-12

        upper = estimate + radius
        selected = int(np.argmin(cost + gamma * upper))
        upper_bound = 2.0 * gamma * radius[optimum]
        max_upper_slack = max(
            max_upper_slack,
            float(objective[selected] - objective[optimum] - upper_bound),
        )
        assert objective[selected] - objective[optimum] <= upper_bound + 1e-12

        baseline = 0
        delta = value - value[baseline]
        delta_estimate = delta + error
        challenger = int(np.argmin(delta_estimate + radius))
        if (
            challenger != baseline
            and delta_estimate[challenger] + radius[challenger] < 0.0
        ):
            safe_checks += 1
            assert delta[challenger] < 0.0

    print(f"trials={trials}")
    print(f"max_point_bound_slack={max_point_slack:.3e}")
    print(f"max_upper_bound_slack={max_upper_slack:.3e}")
    print(f"certified_safe_switches_checked={safe_checks}")


if __name__ == "__main__":
    main()
