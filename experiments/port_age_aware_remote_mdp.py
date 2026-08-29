"""Source-faithful Python port of the official Age-Aware Remote MDP FPBI code.

Upstream:
    https://github.com/AiminLi-Hi/Age-Aware-Remote-MDP
    revision 5ac287edfd7c755948fcae7f4b7cf45cb6460d3d

The original implementation is MATLAB.  This port preserves the array
ordering, candidate waiting times, reference state, and fixed-point updates in
the upstream FPBI folder.  Because MATLAB/Octave is unavailable on the current
machine, outputs are labeled "source-faithful port", not "native
reproduction".  Structural checks verify transition row sums, finite values,
and convergence diagnostics.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class NativeConfig:
    delays: tuple[int, ...] = (1, 10)
    max_wait: int = 30
    iterations: int = 2_000
    tolerance: float = 1e-10


P = np.asarray(
    [
        [[0.9, 0.1], [0.1, 0.9]],
        [[0.6, 0.4], [0.01, 0.99]],
    ],
    dtype=float,
)
R = np.asarray([[40.0, 60.0], [0.0, 20.0]], dtype=float)
P_POWERS = np.asarray(
    [
        [np.linalg.matrix_power(P[action], exponent) for exponent in range(41)]
        for action in range(P.shape[0])
    ]
)


def aoi_threshold(delays: np.ndarray, distribution: np.ndarray) -> float:
    """Literal port of upstream FPBI/AoI_threshold.m."""
    lower, upper = 0.0, 50.0
    c = 25.0
    for _ in range(100):
        if upper - lower <= 0.001:
            break
        c = (lower + upper) / 2.0
        waits = np.maximum(np.ceil(c - 0.5 - delays), 0.0)
        z2 = float(np.sum((delays + waits) ** 2 * distribution))
        z3 = float(np.sum((delays + waits) * distribution))
        fc = z3 - z2 / (2.0 * c)
        if fc == 0.0:
            break
        if fc < 0.0:
            lower = c
        else:
            upper = c
    return c


def q_value(
    s: int,
    delta: int,
    previous_action: int,
    wait: int,
    action: int,
    relative_value: np.ndarray,
    h_opt: float,
    delay_distribution: np.ndarray,
    delays: np.ndarray,
) -> float:
    p1 = P_POWERS[previous_action, int(delays[delta])]
    accumulated = 0.0
    for delay_index, channel_delay in enumerate(delays):
        for step in range(wait + int(channel_delay)):
            accumulated += float(
                p1[s]
                @ P_POWERS[action, step]
                @ R[:, action]
                * delay_distribution[delta, delay_index]
            )
    cycle = wait + float(delays @ delay_distribution[delta])
    continuation = float(
        p1[s]
        @ P_POWERS[action, wait]
        @ relative_value[:, :, action]
        @ delay_distribution[delta]
    )
    return accumulated - h_opt * cycle + continuation


def reference_update(
    relative_value: np.ndarray,
    delay_distribution: np.ndarray,
    delays: np.ndarray,
    mode: str,
    max_wait: int,
) -> tuple[float, int, int]:
    """Port hstar/hstar_AoI/hstar_Zerowait at reference (1,1,1)."""
    s = delta = previous_action = 0
    p1 = P_POWERS[previous_action, int(delays[delta])]
    if mode == "optimal":
        waits = range(max_wait)
    elif mode == "zero_wait":
        waits = (0,)
    elif mode == "aoi":
        threshold = aoi_threshold(delays, delay_distribution[0])
        waits = (
            int(
                max(
                    0.0,
                    np.ceil(threshold - 0.5) - delays[delta],
                )
            ),
        )
    else:
        raise ValueError(mode)

    best = (np.inf, 0, 0)
    for wait in waits:
        for action in range(P.shape[0]):
            accumulated = 0.0
            for delay_index, channel_delay in enumerate(delays):
                # Upstream hstar uses i-1+delay, where wait=i-1.
                for step in range(wait + int(channel_delay)):
                    accumulated += float(
                        p1[s]
                        @ P_POWERS[action, step]
                        @ R[:, action]
                        * delay_distribution[delta, delay_index]
                    )
            continuation = float(
                p1[s]
                @ P_POWERS[action, wait]
                @ relative_value[:, :, action]
                @ delay_distribution[delta]
            )
            cycle = wait + float(delays @ delay_distribution[delta])
            value = (accumulated + continuation) / cycle
            if value < best[0]:
                best = (value, wait, action)
    return float(best[0]), int(best[1]), int(best[2])


def value_update(
    s: int,
    delta: int,
    previous_action: int,
    relative_value: np.ndarray,
    h_opt: float,
    delay_distribution: np.ndarray,
    delays: np.ndarray,
    mode: str,
    max_wait: int,
) -> tuple[float, int, int]:
    if mode == "optimal":
        waits = range(max_wait)
    elif mode == "zero_wait":
        waits = (0,)
    elif mode == "aoi":
        threshold = aoi_threshold(delays, delay_distribution[0])
        waits = (
            int(
                max(
                    0.0,
                    np.ceil(threshold - 0.5) - delays[delta],
                )
            ),
        )
    else:
        raise ValueError(mode)

    best = (np.inf, 0, 0)
    for wait in waits:
        for action in range(P.shape[0]):
            value = q_value(
                s,
                delta,
                previous_action,
                wait,
                action,
                relative_value,
                h_opt,
                delay_distribution,
                delays,
            )
            if value < best[0]:
                best = (value, wait, action)
    return float(best[0]), int(best[1]), int(best[2])


def solve_fpbi(
    probability_short_delay: float,
    config: NativeConfig,
    mode: str,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    delays = np.asarray(config.delays, dtype=int)
    distribution = np.asarray(
        [probability_short_delay, 1.0 - probability_short_delay],
        dtype=float,
    )
    delay_distribution = np.tile(distribution, (len(delays), 1))
    relative_value = np.zeros((2, len(delays), 2), dtype=float)
    wait_policy = np.zeros_like(relative_value, dtype=int)
    action_policy = np.zeros_like(relative_value, dtype=int)
    h_history = np.zeros(config.iterations, dtype=float)

    last_iteration = config.iterations - 1
    for iteration in range(1, config.iterations):
        h_opt, ref_wait, ref_action = reference_update(
            relative_value,
            delay_distribution,
            delays,
            mode,
            config.max_wait,
        )
        h_history[iteration] = h_opt
        new_value = np.zeros_like(relative_value)
        wait_policy[0, 0, 0] = ref_wait
        action_policy[0, 0, 0] = ref_action
        for s in range(2):
            for delta in range(len(delays)):
                for previous_action in range(2):
                    if (s, delta, previous_action) == (0, 0, 0):
                        continue
                    value, wait, action = value_update(
                        s,
                        delta,
                        previous_action,
                        relative_value,
                        h_opt,
                        delay_distribution,
                        delays,
                        mode,
                        config.max_wait,
                    )
                    new_value[s, delta, previous_action] = value
                    wait_policy[s, delta, previous_action] = wait
                    action_policy[s, delta, previous_action] = action
        relative_change = float(
            np.max(np.abs(new_value - relative_value))
        )
        h_change = abs(h_history[iteration] - h_history[iteration - 1])
        relative_value = new_value
        if (
            iteration >= 20
            and relative_change < config.tolerance
            and h_change < config.tolerance
        ):
            last_iteration = iteration
            break

    return (
        float(h_history[last_iteration]),
        wait_policy,
        action_policy,
        h_history[: last_iteration + 1],
    )


def policy_transition(
    wait_policy: np.ndarray,
    action_policy: np.ndarray,
    distribution: np.ndarray,
    delays: np.ndarray,
) -> np.ndarray:
    states = 2 * len(delays) * 2
    transition = np.zeros((states, states), dtype=float)

    def index(s: int, delta: int, action: int) -> int:
        # Matches MATLAB's k+(j-1)*|A|+(i-1)*|A||delay|.
        return action + delta * 2 + s * 2 * len(delays)

    for s in range(2):
        for delta in range(len(delays)):
            for previous_action in range(2):
                wait = int(wait_policy[s, delta, previous_action])
                action = int(action_policy[s, delta, previous_action])
                source_transition = (
                    P_POWERS[previous_action, int(delays[delta])]
                    @ P_POWERS[action, wait]
                )
                row = index(s, delta, previous_action)
                for next_s in range(2):
                    for next_delta in range(len(delays)):
                        column = index(next_s, next_delta, action)
                        transition[row, column] = (
                            source_transition[s, next_s]
                            * distribution[next_delta]
                        )
    return transition


def stationary_distribution(transition: np.ndarray) -> np.ndarray:
    n = transition.shape[0]
    system = np.vstack([transition.T - np.eye(n), np.ones((1, n))])
    target = np.concatenate([np.zeros(n), np.ones(1)])
    stationary, *_ = np.linalg.lstsq(system, target, rcond=None)
    return stationary


def average_age(
    wait_policy: np.ndarray,
    action_policy: np.ndarray,
    distribution: np.ndarray,
    delays: np.ndarray,
) -> tuple[float, float]:
    transition = policy_transition(
        wait_policy, action_policy, distribution, delays
    )
    row_error = float(np.max(np.abs(transition.sum(axis=1) - 1.0)))
    stationary = stationary_distribution(transition)

    def index(s: int, delta: int, action: int) -> int:
        return action + delta * 2 + s * 2 * len(delays)

    numerator = 0.0
    denominator = 0.0
    for s in range(2):
        for delta in range(len(delays)):
            for previous_action in range(2):
                probability = stationary[index(s, delta, previous_action)]
                cycle = (
                    delays[delta]
                    + wait_policy[s, delta, previous_action]
                )
                numerator += probability * cycle**2
                denominator += probability * cycle
    age = (
        numerator / (2.0 * denominator)
        + float(delays @ distribution)
        - 0.5
    )
    return float(age), row_error


def analytic_aoi_age(
    delays: np.ndarray, distribution: np.ndarray
) -> float:
    threshold = aoi_threshold(delays, distribution)
    waits = np.maximum(
        0.0, np.ceil(threshold - 0.5) - delays
    )
    cycles = delays + waits
    return float(
        np.sum(cycles**2 * distribution)
        / (2.0 * np.sum(cycles * distribution))
        + delays @ distribution
        - 0.5
    )


def analytic_zero_wait_age(
    delays: np.ndarray, distribution: np.ndarray
) -> float:
    return float(
        np.sum(delays**2 * distribution)
        / (2.0 * np.sum(delays * distribution))
        + delays @ distribution
        - 0.5
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = NativeConfig(iterations=60) if args.quick else NativeConfig()
    probabilities = (
        np.asarray([0.5])
        if args.quick
        else np.arange(0.05, 1.001, 0.05)
    )
    delays = np.asarray(config.delays, dtype=int)
    rows = []
    histories = []

    for probability in probabilities:
        distribution = np.asarray(
            [probability, 1.0 - probability], dtype=float
        )
        for mode in ("optimal", "aoi", "zero_wait"):
            h_opt, waits, actions, history = solve_fpbi(
                float(probability), config, mode
            )
            age, row_error = average_age(
                waits, actions, distribution, delays
            )
            rows.append(
                {
                    "short_delay_probability": probability,
                    "policy": mode,
                    "average_cost": h_opt,
                    "average_age_from_policy": age,
                    "max_transition_row_error": row_error,
                    "last_h_change": abs(history[-1] - history[-2]),
                    "max_wait": int(np.max(waits)),
                }
            )
            for iteration, value in enumerate(history):
                histories.append(
                    {
                        "short_delay_probability": probability,
                        "policy": mode,
                        "iteration": iteration,
                        "h": value,
                    }
                )
        rows.append(
            {
                "short_delay_probability": probability,
                "policy": "aoi_analytic_age",
                "average_cost": np.nan,
                "average_age_from_policy": analytic_aoi_age(
                    delays, distribution
                ),
                "max_transition_row_error": 0.0,
                "last_h_change": np.nan,
                "max_wait": np.nan,
            }
        )
        rows.append(
            {
                "short_delay_probability": probability,
                "policy": "zero_wait_analytic_age",
                "average_cost": np.nan,
                "average_age_from_policy": analytic_zero_wait_age(
                    delays, distribution
                ),
                "max_transition_row_error": 0.0,
                "last_h_change": np.nan,
                "max_wait": 0.0,
            }
        )
        print(f"completed p={probability:.2f}")

    result = pd.DataFrame(rows)
    history = pd.DataFrame(histories)
    if (
        result.max_transition_row_error.max() > 1e-10
        or not np.isfinite(
            result[result.policy.isin(("optimal", "aoi", "zero_wait"))][
                "average_cost"
            ]
        ).all()
    ):
        raise RuntimeError("structural validation failed")

    root = Path(__file__).resolve().parents[1]
    output = root / "results" / "age_aware_remote_mdp_port"
    output.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    result.to_csv(output / f"summary{suffix}.csv", index=False)
    history.to_csv(output / f"history{suffix}.csv", index=False)
    print(result.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"Wrote results to {output}")


if __name__ == "__main__":
    main()
