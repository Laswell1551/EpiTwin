"""Numerical consistency checks for the EpiTwin theory note.

These tests do not prove the theorems. They catch indexing, sorting, sign, and
support-function mistakes by comparing the closed forms with exhaustive
finite-action calculations on random small instances.
"""

from __future__ import annotations

import itertools

import numpy as np


def actions(k: int, m: int) -> list[np.ndarray]:
    result = []
    for subset in itertools.combinations(range(k), m):
        vector = np.zeros(k)
        vector[list(subset)] = 1.0
        result.append(vector)
    return result


def box_support(direction: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    extreme = np.where(direction >= 0.0, upper, lower)
    return float(direction @ extreme)


def general_box_certificate(
    selected: np.ndarray,
    feasible: list[np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    return max(
        box_support(candidate - selected, lower, upper)
        for candidate in feasible
    )


def topm_closed_form(
    selected: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> float:
    inside = selected.astype(bool)
    lower_in = np.sort(lower[inside])
    upper_out = np.sort(upper[~inside])[::-1]
    k_max = min(len(lower_in), len(upper_out))
    prefix = np.concatenate(
        [[0.0], np.cumsum(upper_out[:k_max] - lower_in[:k_max])]
    )
    return float(prefix.max())


def verify_box_trials(rng: np.random.Generator, trials: int = 1000) -> None:
    for _ in range(trials):
        k = int(rng.integers(3, 9))
        m = int(rng.integers(1, k))
        mean = rng.normal(size=k)
        radius = rng.uniform(0.01, 1.5, size=k)
        lower, upper = mean - radius, mean + radius
        feasible = actions(k, m)
        selected = feasible[int(np.argmax([a @ mean for a in feasible]))]
        general = general_box_certificate(selected, feasible, lower, upper)
        closed = topm_closed_form(selected, lower, upper)
        if not np.isclose(general, closed, atol=1e-10):
            raise AssertionError((general, closed, k, m))

        inside = selected.astype(bool)
        separated = lower[inside].min() >= upper[~inside].max()
        if separated != np.isclose(closed, 0.0, atol=1e-10):
            raise AssertionError(("certificate mismatch", closed, separated))


def verify_ellipsoid_trials(
    rng: np.random.Generator, trials: int = 500
) -> None:
    for _ in range(trials):
        k = int(rng.integers(3, 8))
        m = int(rng.integers(1, k))
        mean = rng.normal(size=k)
        matrix = rng.normal(size=(k, k))
        covariance = matrix @ matrix.T + 1e-3 * np.eye(k)
        beta = float(rng.uniform(0.1, 3.0))
        feasible = actions(k, m)
        selected = feasible[int(np.argmax([a @ mean for a in feasible]))]
        for candidate in feasible:
            direction = candidate - selected
            variance = float(direction @ covariance @ direction)
            formula = float(direction @ mean + beta * np.sqrt(variance))
            if variance == 0.0:
                constructed = float(direction @ mean)
            else:
                # Construct the ellipsoid boundary point that maximizes d^T s.
                root = np.linalg.cholesky(covariance)
                z = beta * (root.T @ direction) / np.linalg.norm(
                    root.T @ direction
                )
                state = mean + root @ z
                constructed = float(direction @ state)
            if not np.isclose(formula, constructed, atol=1e-9):
                raise AssertionError((formula, constructed))


def verify_discrete_voi(rng: np.random.Generator, trials: int = 1000) -> None:
    for _ in range(trials):
        states = int(rng.integers(2, 8))
        decisions = int(rng.integers(2, 8))
        observations = int(rng.integers(2, 6))
        prior = rng.dirichlet(np.ones(states))
        likelihood = rng.dirichlet(np.ones(observations), size=states)
        loss = rng.uniform(0.0, 2.0, size=(decisions, states))

        pre_risk = np.min(loss @ prior)
        observation_prob = prior @ likelihood
        post_risk = 0.0
        for y in range(observations):
            posterior = prior * likelihood[:, y] / observation_prob[y]
            post_risk += observation_prob[y] * np.min(loss @ posterior)
        if pre_risk + 1e-12 < post_risk:
            raise AssertionError((pre_risk, post_risk))


def main() -> None:
    rng = np.random.default_rng(20260718)
    verify_box_trials(rng)
    verify_ellipsoid_trials(rng)
    verify_discrete_voi(rng)
    print("THEORY_NUMERICAL_CHECK_PASS")
    print("box_closed_form_trials=1000")
    print("ellipsoid_support_trials=500")
    print("discrete_voi_trials=1000")


if __name__ == "__main__":
    main()
