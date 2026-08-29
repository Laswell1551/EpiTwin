"""Anytime-valid quantile-exceedance gate for EpiSync-Q.

The gate does not assume Gaussian observations.  For each predictable tail
threshold q_j it consumes X_j = 1{D > q_j}.  Under the conditional null

    P(X_j = 1 | F_{n-1}, selected identity) <= p_j,

the Bernoulli likelihood ratio against theta_j > p_j is a conditional
e-variable.  Mixing over tail levels, alternatives, and change points retains
the e-process property.  Heavy tails and temporal dependence are allowed when
the stated conditional coverage is valid; they are not magically repaired
when a marginal or otherwise misspecified threshold is supplied.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class QuantileMixtureEGate:
    """Finite-horizon mixture e-process for predictable tail exceedances."""

    max_observations: int
    alpha: float = 0.05
    tail_prob_grid: tuple[float, ...] = (0.20, 0.10, 0.05, 0.02)
    inflation_grid: tuple[float, ...] = (1.5, 2.0, 4.0)
    observations: int = 0
    alarmed: bool = False
    alarm_observation: int | None = None
    max_log_e: float = 0.0
    _pairs: tuple[tuple[int, float, float], ...] = field(init=False, repr=False)
    _log_components: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_observations <= 0:
            raise ValueError("max_observations must be positive")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        probs = np.asarray(self.tail_prob_grid, dtype=float)
        if probs.ndim != 1 or len(probs) == 0:
            raise ValueError("tail_prob_grid must be a nonempty vector")
        if np.any((probs <= 0.0) | (probs >= 1.0)):
            raise ValueError("tail probabilities must lie in (0, 1)")
        if len(set(float(value) for value in probs)) != len(probs):
            raise ValueError("tail probabilities must be unique")
        if any(multiplier <= 1.0 for multiplier in self.inflation_grid):
            raise ValueError("inflation multipliers must exceed one")

        pairs: list[tuple[int, float, float]] = []
        for index, probability in enumerate(probs):
            for multiplier in self.inflation_grid:
                alternative = float(probability * multiplier)
                if probability < alternative < 1.0:
                    pairs.append((index, float(probability), alternative))
        if not pairs:
            raise ValueError("no feasible probability/alternative pairs")
        self._pairs = tuple(pairs)
        self._log_components = np.full(len(self._pairs), -np.inf, dtype=float)

    @property
    def log_threshold(self) -> float:
        return float(np.log(1.0 / self.alpha))

    @property
    def component_count(self) -> int:
        return len(self._pairs)

    def one_step_log_factors(self, exceedances: np.ndarray) -> np.ndarray:
        """Return one log e-factor per locked (tail probability, alternative)."""

        values = np.asarray(exceedances, dtype=bool).reshape(-1)
        if len(values) != len(self.tail_prob_grid):
            raise ValueError("one exceedance indicator is required per tail level")
        factors = np.empty(len(self._pairs), dtype=float)
        for position, (index, probability, alternative) in enumerate(self._pairs):
            if values[index]:
                factors[position] = np.log(alternative / probability)
            else:
                factors[position] = np.log(
                    (1.0 - alternative) / (1.0 - probability)
                )
        return factors

    def update_exceedances(self, exceedances: np.ndarray) -> bool:
        """Update using a row or matrix of predictable-threshold exceedances."""

        if self.alarmed:
            return True
        matrix = np.asarray(exceedances, dtype=bool)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.tail_prob_grid):
            raise ValueError("exceedances must have shape (n, len(tail_prob_grid))")

        log_start_weight = -np.log(
            float(self.max_observations * self.component_count)
        )
        for row in matrix:
            if self.observations >= self.max_observations:
                break
            self.observations += 1
            log_factor = self.one_step_log_factors(row)
            self._log_components = log_factor + np.logaddexp(
                self._log_components, log_start_weight
            )
            future_mass = max(
                0.0, 1.0 - self.observations / self.max_observations
            )
            log_active = float(np.logaddexp.reduce(self._log_components))
            log_total = (
                log_active
                if future_mass == 0.0
                else float(np.logaddexp(log_active, np.log(future_mass)))
            )
            self.max_log_e = max(self.max_log_e, log_total)
            if log_total >= self.log_threshold:
                self.alarmed = True
                self.alarm_observation = self.observations
                break
        return self.alarmed

    def update_scores(
        self, scores: np.ndarray, thresholds: np.ndarray
    ) -> bool:
        """Convert scalar anomaly scores to exceedances and update the gate."""

        score_values = np.asarray(scores, dtype=float).reshape(-1)
        threshold_values = np.asarray(thresholds, dtype=float)
        if threshold_values.ndim == 1:
            if len(threshold_values) != len(self.tail_prob_grid):
                raise ValueError("one threshold is required per tail level")
            threshold_values = np.broadcast_to(
                threshold_values, (len(score_values), len(threshold_values))
            )
        if threshold_values.shape != (
            len(score_values),
            len(self.tail_prob_grid),
        ):
            raise ValueError("thresholds must have shape (n, len(tail_prob_grid))")
        if not np.isfinite(score_values).all() or not np.isfinite(
            threshold_values
        ).all():
            raise ValueError("scores and thresholds must be finite")
        return self.update_exceedances(
            score_values[:, None] > threshold_values
        )


def bernoulli_e_factor_expectation(
    true_probability: float,
    null_probability: float,
    alternative_probability: float,
) -> float:
    """Exact expectation used by unit tests and the audit manifest."""

    if not 0.0 <= true_probability <= null_probability < alternative_probability < 1.0:
        raise ValueError("require 0 <= true <= null < alternative < 1")
    return float(
        true_probability * alternative_probability / null_probability
        + (1.0 - true_probability)
        * (1.0 - alternative_probability)
        / (1.0 - null_probability)
    )

