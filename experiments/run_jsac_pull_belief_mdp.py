"""Finite-state pull-control reimplementation for the JSAC task family.

The model follows the pull architecture in:
  Talli et al., "Pragmatic Communication for Remote Control of Finite-State
  Markov Processes," IEEE JSAC, 2025.

We solve the finite-T_max receiver belief MDP exactly by discounted value
iteration.  The state stores the last received physical state and the complete
control-action history since that update; hence its belief is exact.  A pull
reveals the current state before control, so the pull action includes a
state-contingent control map.  This is a faithful solution of the paper's
pull-side information structure, but it is an independent reimplementation,
not the authors' MPI code or their random 10/30-state numerical instance.

The transition and cost matrices use the official Age-Aware Remote MDP
two-state example to provide a public, fixed common task.
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


P = np.asarray(
    [
        [[0.9, 0.1], [0.1, 0.9]],
        [[0.6, 0.4], [0.01, 0.99]],
    ],
    dtype=float,
)
COST = np.asarray([[40.0, 60.0], [0.0, 20.0]], dtype=float)
REWARD = -COST


@dataclass(frozen=True)
class Config:
    t_max: int = 6
    gamma: float = 0.95
    tolerance: float = 1e-11
    max_iterations: int = 20_000
    betas: tuple[float, ...] = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0)


BeliefState = tuple[int, tuple[int, ...]]
PolicyAction = tuple[str, tuple[int, ...]]


def full_state_control_q(gamma: float) -> np.ndarray:
    """Optimal fully observed downstream controller used in fixed-policy tests."""
    value = np.zeros(P.shape[1], dtype=float)
    for _ in range(100_000):
        q_values = np.column_stack(
            [
                REWARD[:, action] + gamma * P[action] @ value
                for action in range(P.shape[0])
            ]
        )
        updated = np.max(q_values, axis=1)
        if np.max(np.abs(updated - value)) < 1e-13:
            value = updated
            break
        value = updated
    return np.column_stack(
        [
            REWARD[:, action] + gamma * P[action] @ value
            for action in range(P.shape[0])
        ]
    )


def enumerate_belief_states(t_max: int) -> list[BeliefState]:
    states: list[BeliefState] = []
    for last_state in range(P.shape[1]):
        for age in range(t_max + 1):
            for history in itertools.product(range(P.shape[0]), repeat=age):
                states.append((last_state, tuple(history)))
    return states


def belief_from_state(state: BeliefState) -> np.ndarray:
    last_state, history = state
    belief = np.zeros(P.shape[1], dtype=float)
    belief[last_state] = 1.0
    for action in history:
        belief = belief @ P[action]
    return belief


def expected_reward(belief: np.ndarray, action: int) -> float:
    return float(belief @ REWARD[:, action])


def action_space(state: BeliefState, t_max: int) -> list[PolicyAction]:
    _, history = state
    actions: list[PolicyAction] = []
    if len(history) < t_max:
        for action in range(P.shape[0]):
            actions.append(("wait", (action,)))
    for mapping in itertools.product(
        range(P.shape[0]), repeat=P.shape[1]
    ):
        actions.append(("pull", tuple(mapping)))
    return actions


def solve_pull_mdp(
    config: Config, beta: float, fixed_controller: bool = False
) -> tuple[list[BeliefState], list[PolicyAction], np.ndarray, float, int]:
    states = enumerate_belief_states(config.t_max)
    index = {state: i for i, state in enumerate(states)}
    beliefs = [belief_from_state(state) for state in states]
    values = np.zeros(len(states), dtype=float)
    policy: list[PolicyAction] = [("wait", (0,)) for _ in states]
    residual = np.inf
    downstream_q = full_state_control_q(config.gamma)
    state_control = tuple(
        int(np.argmax(downstream_q[s])) for s in range(P.shape[1])
    )

    for iteration in range(1, config.max_iterations + 1):
        updated = np.empty_like(values)
        new_policy: list[PolicyAction] = []
        for state_index, state in enumerate(states):
            last_state, history = state
            belief = beliefs[state_index]
            best_value = -np.inf
            best_action: PolicyAction | None = None
            if fixed_controller:
                candidates: list[PolicyAction] = []
                if len(history) < config.t_max:
                    wait_control = int(np.argmax(belief @ downstream_q))
                    candidates.append(("wait", (wait_control,)))
                candidates.append(("pull", state_control))
            else:
                candidates = action_space(state, config.t_max)
            for kind, controls in candidates:
                if kind == "wait":
                    control = controls[0]
                    successor = (last_state, history + (control,))
                    q_value = expected_reward(
                        belief, control
                    ) + config.gamma * values[index[successor]]
                else:
                    # Pull is chosen before observing s; control can depend on
                    # the newly revealed state.
                    q_value = -beta
                    for physical_state, probability in enumerate(belief):
                        control = controls[physical_state]
                        successor = (physical_state, (control,))
                        q_value += probability * (
                            REWARD[physical_state, control]
                            + config.gamma * values[index[successor]]
                        )
                if q_value > best_value:
                    best_value = q_value
                    best_action = (kind, controls)
            updated[state_index] = best_value
            assert best_action is not None
            new_policy.append(best_action)
        residual = float(np.max(np.abs(updated - values)))
        values = updated
        policy = new_policy
        if residual < config.tolerance:
            break
    else:
        raise RuntimeError("value iteration did not converge")
    return states, policy, values, residual, iteration


def myopic_policy(
    states: list[BeliefState],
    beta: float,
    t_max: int,
    threshold: int | None,
) -> list[PolicyAction]:
    policy: list[PolicyAction] = []
    downstream_q = full_state_control_q(0.95)
    state_control = tuple(
        int(np.argmax(downstream_q[s])) for s in range(P.shape[1])
    )
    for state in states:
        belief = belief_from_state(state)
        wait_control = int(np.argmax(belief @ downstream_q))
        wait_value = expected_reward(belief, wait_control)
        pull_value = -beta + float(
            np.sum(
                [
                    belief[s] * REWARD[s, state_control[s]]
                    for s in range(P.shape[1])
                ]
            )
        )
        forced = len(state[1]) >= t_max
        if threshold is not None:
            should_pull = forced or len(state[1]) >= threshold
        else:
            should_pull = forced or pull_value > wait_value
        policy.append(
            ("pull", state_control)
            if should_pull
            else ("wait", (wait_control,))
        )
    return policy


def finite_horizon_fixed_policy(
    states: list[BeliefState],
    beta: float,
    t_max: int,
    gamma: float,
    horizon: int,
) -> list[PolicyAction]:
    """Roll out from the myopic policy value with fixed downstream control."""
    index = {state: i for i, state in enumerate(states)}
    beliefs = [belief_from_state(state) for state in states]
    downstream_q = full_state_control_q(gamma)
    state_control = tuple(
        int(np.argmax(downstream_q[s])) for s in range(P.shape[1])
    )
    base_policy = myopic_policy(
        states, beta, t_max, threshold=None
    )
    values = belief_policy_value(
        states, base_policy, beta, gamma
    )
    policy = base_policy

    for _ in range(horizon):
        updated = np.empty_like(values)
        new_policy: list[PolicyAction] = []
        for state_index, state in enumerate(states):
            last_state, history = state
            belief = beliefs[state_index]
            candidates: list[PolicyAction] = []
            if len(history) < t_max:
                wait_control = int(np.argmax(belief @ downstream_q))
                candidates.append(("wait", (wait_control,)))
            candidates.append(("pull", state_control))
            best_value = -np.inf
            best_action = candidates[0]
            for kind, controls in candidates:
                if kind == "wait":
                    control = controls[0]
                    successor = (last_state, history + (control,))
                    q_value = expected_reward(
                        belief, control
                    ) + gamma * values[index[successor]]
                else:
                    q_value = -beta
                    for physical_state, probability in enumerate(belief):
                        control = controls[physical_state]
                        successor = (physical_state, (control,))
                        q_value += probability * (
                            REWARD[physical_state, control]
                            + gamma * values[index[successor]]
                        )
                if q_value > best_value:
                    best_value = q_value
                    best_action = (kind, controls)
            updated[state_index] = best_value
            new_policy.append(best_action)
        values = updated
        policy = new_policy
    return policy


def belief_policy_value(
    states: list[BeliefState],
    policy: list[PolicyAction],
    beta: float,
    gamma: float,
) -> np.ndarray:
    """Evaluate a fixed policy on the receiver belief-state MDP."""
    index = {state: i for i, state in enumerate(states)}
    beliefs = [belief_from_state(state) for state in states]
    values = np.zeros(len(states), dtype=float)
    for _ in range(100_000):
        updated = np.empty_like(values)
        for state_index, state in enumerate(states):
            last_state, history = state
            belief = beliefs[state_index]
            kind, controls = policy[state_index]
            if kind == "wait":
                control = controls[0]
                successor = (last_state, history + (control,))
                updated[state_index] = expected_reward(
                    belief, control
                ) + gamma * values[index[successor]]
            else:
                q_value = -beta
                for physical_state, probability in enumerate(belief):
                    control = controls[physical_state]
                    successor = (physical_state, (control,))
                    q_value += probability * (
                        REWARD[physical_state, control]
                        + gamma * values[index[successor]]
                    )
                updated[state_index] = q_value
        if np.max(np.abs(updated - values)) < 1e-13:
            values = updated
            break
        values = updated
    return values


def composite_transition_and_metrics(
    states: list[BeliefState],
    policy: list[PolicyAction],
    beta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    belief_index = {state: i for i, state in enumerate(states)}
    physical_states = P.shape[1]
    n = physical_states * len(states)
    transition = np.zeros((n, n), dtype=float)
    reward = np.zeros(n, dtype=float)
    communication = np.zeros(n, dtype=float)

    def index(physical_state: int, belief_state_index: int) -> int:
        return physical_state * len(states) + belief_state_index

    for physical_state in range(physical_states):
        for b_index, state in enumerate(states):
            kind, controls = policy[b_index]
            row = index(physical_state, b_index)
            if kind == "pull":
                control = controls[physical_state]
                successor_belief = (physical_state, (control,))
                communication[row] = 1.0
            else:
                control = controls[0]
                successor_belief = (state[0], state[1] + (control,))
            reward[row] = REWARD[physical_state, control] - (
                beta if kind == "pull" else 0.0
            )
            successor_index = belief_index[successor_belief]
            for next_physical_state in range(physical_states):
                column = index(next_physical_state, successor_index)
                transition[row, column] += P[
                    control, physical_state, next_physical_state
                ]
    return transition, reward, communication


def stationary_distribution(transition: np.ndarray) -> np.ndarray:
    n = transition.shape[0]
    system = np.vstack([transition.T - np.eye(n), np.ones((1, n))])
    target = np.concatenate([np.zeros(n), np.ones(1)])
    stationary, *_ = np.linalg.lstsq(system, target, rcond=None)
    return stationary


def evaluate_policy(
    states: list[BeliefState],
    policy: list[PolicyAction],
    beta: float,
) -> dict[str, float]:
    transition, net_reward, communication = (
        composite_transition_and_metrics(states, policy, beta)
    )
    row_error = float(np.max(np.abs(transition.sum(axis=1) - 1.0)))
    stationary = stationary_distribution(transition)
    avg_net = float(stationary @ net_reward)
    channel_use = float(stationary @ communication)
    control_reward = avg_net + beta * channel_use
    return {
        "average_control_reward": control_reward,
        "average_channel_use": channel_use,
        "average_net_utility": avg_net,
        "max_transition_row_error": row_error,
        "stationary_mass_error": abs(float(np.sum(stationary)) - 1.0),
        "min_stationary_mass": float(np.min(stationary)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = (
        Config(t_max=4, betas=(0.0, 5.0, 20.0))
        if args.quick
        else Config()
    )
    rows: list[dict[str, float | int | str]] = []

    for beta in config.betas:
        states, joint_policy, _, residual, iterations = solve_pull_mdp(
            config, beta, fixed_controller=False
        )
        (
            _,
            fixed_policy,
            _,
            fixed_residual,
            fixed_iterations,
        ) = solve_pull_mdp(
            config, beta, fixed_controller=True
        )
        policies: list[tuple[str, list[PolicyAction]]] = [
            ("jsac_pull_joint_optimal", joint_policy),
            ("jsac_pull_fixed_controller", fixed_policy),
            (
                "episync_myopic_value",
                myopic_policy(
                    states, beta, config.t_max, threshold=None
                ),
            ),
        ]
        for lookahead in (2, 4, 8):
            policies.append(
                (
                    f"episync_lookahead_{lookahead}",
                    finite_horizon_fixed_policy(
                        states,
                        beta,
                        config.t_max,
                        config.gamma,
                        lookahead,
                    ),
                )
            )
        for threshold in range(1, config.t_max + 1):
            policies.append(
                (
                    f"aoi_threshold_{threshold}",
                    myopic_policy(
                        states,
                        beta,
                        config.t_max,
                        threshold=threshold,
                    ),
                )
            )
        for method, policy in policies:
            metrics = evaluate_policy(states, policy, beta)
            rows.append(
                {
                    "beta": beta,
                    "method": method,
                    "t_max": config.t_max,
                    "belief_states": len(states),
                    "bellman_residual": (
                        residual
                        if method == "jsac_pull_joint_optimal"
                        else fixed_residual
                        if method == "jsac_pull_fixed_controller"
                        else np.nan
                    ),
                    "value_iterations": (
                        iterations
                        if method == "jsac_pull_joint_optimal"
                        else fixed_iterations
                        if method == "jsac_pull_fixed_controller"
                        else np.nan
                    ),
                    **metrics,
                }
            )
        print(
            f"completed beta={beta:g}; states={len(states)}; "
            f"residual={residual:.3e}"
        )

    results = pd.DataFrame(rows)
    if (
        results.max_transition_row_error.max() > 1e-12
        or results.stationary_mass_error.max() > 1e-10
        or results.min_stationary_mass.min() < -1e-10
    ):
        raise RuntimeError("structural validation failed")

    root = Path(__file__).resolve().parents[1]
    output = root / "results" / "jsac_pull_belief_mdp"
    output.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    results.to_csv(output / f"summary{suffix}.csv", index=False)
    print(
        results[
            [
                "beta",
                "method",
                "average_control_reward",
                "average_channel_use",
                "average_net_utility",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.6f}")
    )
    print(f"Wrote results to {output}")


if __name__ == "__main__":
    main()
