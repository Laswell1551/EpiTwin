"""Exact GoT joint-policy enumeration on a documented binary special case.

The transition factorization, information structure, unreliable-channel
estimate update, and average GoT + sampling-cost objective follow the 2024
IEEE TCOM GoT paper.  The paper source does not publish its complete numerical
controlled transition tensor, so this script uses an independently declared
binary instance and must not be described as reproducing the authors' figure.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT
    / "external_baselines"
    / "top_venue_sources"
    / "tcomm_got"
    / "semanreviewonecolumn.tex"
)
OUT = ROOT / "results" / "got_exact_special_case"

STATES = tuple(itertools.product((0, 1), repeat=2))  # (X, Xhat)
STATE_INDEX = {state: i for i, state in enumerate(STATES)}
ACTUATION_POLICIES = tuple(itertools.product((0, 1, 2), repeat=2))
SAMPLING_POLICIES = tuple(itertools.product((0, 1), repeat=len(STATES)))

# P[action, X, Xnext]. Action 1 mitigates the undesirable state.
CONTROLLED_SOURCE = np.asarray(
    [
        [[0.82, 0.18], [0.08, 0.92]],
        [[0.90, 0.10], [0.35, 0.65]],
        [[0.95, 0.05], [0.65, 0.35]],
    ],
    dtype=float,
)
INHERENT_COST = np.asarray([0.0, 10.0])
ACTUATION_GAIN = 3.5
# Moderate and strong mitigation actions trade immediate gain, resource cost,
# and future source dynamics.  Myopic perfect-state control is (0, 2).
ACTUATION_COST = 1.5


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def got_cost(x: int, actuation: int) -> float:
    return (
        max(INHERENT_COST[x] - ACTUATION_GAIN * actuation, 0.0)
        + ACTUATION_COST * actuation
    )


def transition(
    sampling_policy: tuple[int, ...],
    actuation_policy: tuple[int, ...],
    success_probability: float,
) -> np.ndarray:
    matrix = np.zeros((len(STATES), len(STATES)))
    for row, (x, xhat) in enumerate(STATES):
        sample = sampling_policy[row]
        actuation = actuation_policy[xhat]
        for xnext in (0, 1):
            px = CONTROLLED_SOURCE[actuation, x, xnext]
            if sample:
                matrix[row, STATE_INDEX[(xnext, x)]] += px * success_probability
                matrix[row, STATE_INDEX[(xnext, xhat)]] += px * (
                    1.0 - success_probability
                )
            else:
                matrix[row, STATE_INDEX[(xnext, xhat)]] += px
    return matrix


def limiting_distribution(matrix: np.ndarray) -> np.ndarray:
    """Long-run distribution from a declared uniform initial state."""
    distribution = np.full(len(STATES), 1.0 / len(STATES))
    for _ in range(100_000):
        updated = distribution @ matrix
        if np.max(np.abs(updated - distribution)) < 1e-14:
            return updated / updated.sum()
        distribution = updated
    raise RuntimeError("stationary iteration did not converge")


def evaluate(
    sampling_policy: tuple[int, ...],
    actuation_policy: tuple[int, ...],
    success_probability: float,
    sampling_cost: float,
) -> dict[str, float]:
    matrix = transition(
        sampling_policy, actuation_policy, success_probability
    )
    distribution = limiting_distribution(matrix)
    costs = np.asarray(
        [
            got_cost(x, actuation_policy[xhat])
            + sampling_cost * sampling_policy[i]
            for i, (x, xhat) in enumerate(STATES)
        ]
    )
    return {
        "average_cost": float(distribution @ costs),
        "sampling_rate": float(distribution @ np.asarray(sampling_policy)),
        "mismatch_probability": float(
            sum(
                distribution[i]
                for i, (x, xhat) in enumerate(STATES)
                if x != xhat
            )
        ),
        "max_transition_row_error": float(
            np.max(np.abs(matrix.sum(axis=1) - 1.0))
        ),
        "stationary_error": float(
            np.max(np.abs(distribution @ matrix - distribution))
        ),
    }


def best_policy(
    success_probability: float,
    sampling_cost: float,
    actuation_policies: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], tuple[int, ...], dict[str, float]]:
    best = None
    for actuation_policy in actuation_policies:
        for sampling_policy in SAMPLING_POLICIES:
            result = evaluate(
                sampling_policy,
                actuation_policy,
                success_probability,
                sampling_cost,
            )
            key = (result["average_cost"], result["sampling_rate"])
            if best is None or key < best[0]:
                best = (key, sampling_policy, actuation_policy, result)
    assert best is not None
    return best[1], best[2], best[3]


def episync_myopic_policy(
    success_probability: float,
    sampling_cost: float,
    actuation_policy: tuple[int, ...],
) -> tuple[int, ...]:
    """Query when exact one-transition GoT savings exceeds query cost."""
    decisions = []
    for x, xhat in STATES:
        current_action = actuation_policy[xhat]
        no_sample = 0.0
        sample = sampling_cost
        for xnext in (0, 1):
            px = CONTROLLED_SOURCE[current_action, x, xnext]
            no_sample += px * got_cost(xnext, actuation_policy[xhat])
            sample += px * (
                success_probability * got_cost(xnext, actuation_policy[x])
                + (1.0 - success_probability)
                * got_cost(xnext, actuation_policy[xhat])
            )
        decisions.append(int(sample < no_sample))
    return tuple(decisions)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    greedy_actuation = (0, 2)
    for success_probability in (0.3, 0.6, 0.9):
        for sampling_cost in (0.0, 1.0, 2.0, 4.0, 8.0):
            joint_s, joint_a, joint_result = best_policy(
                success_probability,
                sampling_cost,
                ACTUATION_POLICIES,
            )
            fixed_s, _, fixed_result = best_policy(
                success_probability,
                sampling_cost,
                (greedy_actuation,),
            )
            policies = {
                "got_joint_exact": (joint_s, joint_a, joint_result),
                "got_fixed_controller_exact": (
                    fixed_s,
                    greedy_actuation,
                    fixed_result,
                ),
                "episync_myopic_got": (
                    episync_myopic_policy(
                        success_probability,
                        sampling_cost,
                        greedy_actuation,
                    ),
                    greedy_actuation,
                    None,
                ),
                "aoii_mismatch": (
                    tuple(int(x != xhat) for x, xhat in STATES),
                    greedy_actuation,
                    None,
                ),
                "always_sample": (
                    (1,) * len(STATES),
                    greedy_actuation,
                    None,
                ),
                "never_sample": (
                    (0,) * len(STATES),
                    greedy_actuation,
                    None,
                ),
            }
            for method, (sampling_policy, actuation_policy, result) in policies.items():
                if result is None:
                    result = evaluate(
                        sampling_policy,
                        actuation_policy,
                        success_probability,
                        sampling_cost,
                    )
                rows.append(
                    {
                        "success_probability": success_probability,
                        "sampling_cost": sampling_cost,
                        "method": method,
                        **result,
                        "sampling_policy": "".join(map(str, sampling_policy)),
                        "actuation_policy": "".join(map(str, actuation_policy)),
                    }
                )
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "summary.csv", index=False)
    manifest = {
        "experiment": "exact deterministic GoT joint-policy enumeration",
        "scope": "equation-faithful independent binary special case",
        "not_claimed": "numerical reproduction of the authors' unpublished transition tensor",
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": sha256(SOURCE),
        "states": ["X", "Xhat"],
        "state_order": [list(state) for state in STATES],
        "controlled_source_transition": CONTROLLED_SOURCE.tolist(),
        "inherent_cost": INHERENT_COST.tolist(),
        "actuation_gain": ACTUATION_GAIN,
        "actuation_cost": ACTUATION_COST,
        "joint_deterministic_policies_enumerated": len(ACTUATION_POLICIES)
        * len(SAMPLING_POLICIES),
        "initial_distribution": "uniform over (X, Xhat)",
        "source_equations": ["Source", "as0", "as1", "p1", "got"],
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    piv = results.pivot_table(
        index=["success_probability", "sampling_cost"],
        columns="method",
        values="average_cost",
    )
    (OUT / "REPORT.md").write_text(
        "# Exact GoT binary special case\n\n"
        "This is an equation-faithful independent instance, not a numerical "
        "reproduction of the authors' unpublished transition tensor.\n\n"
        + piv.to_markdown(floatfmt=".6f")
        + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {len(results)} rows; max row error="
        f"{results.max_transition_row_error.max():.3e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
