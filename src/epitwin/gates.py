"""Anytime-valid e-process gates used by EpiTwin.

This module is a dependency-light public mirror of the frozen implementations
in ``experiments/sequential_e_gate.py`` and
``experiments/robust_quantile_gate.py``. The experiment files are deliberately
left unchanged because their byte hashes are part of the released evidence
manifests. Compatibility tests compare every public update path against those
frozen implementations on the supported input domain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MixtureEGate:
    """Finite-horizon variance-inflation mixture e-process.

    The alarm is absorbing. ``update`` consumes one or more nonnegative,
    finite bundle-level normalized innovation squared (NIS) values.
    """

    max_observations: int
    alpha: float = 0.05
    rho_grid: tuple[float, ...] = (1.02, 1.05, 1.10, 1.20, 1.50, 2.00)
    observations: int = 0
    alarmed: bool = False
    alarm_observation: int | None = None
    max_log_e: float = 0.0
    _log_components: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_observations <= 0:
            raise ValueError("max_observations must be positive")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        rho = np.asarray(self.rho_grid, dtype=float)
        if rho.ndim != 1 or len(rho) == 0:
            raise ValueError("rho_grid must be a nonempty vector")
        if not np.isfinite(rho).all():
            raise ValueError("rho_grid must contain only finite values")
        if np.any(rho <= 1.0):
            raise ValueError(
                "every variance-inflation alternative must exceed one"
            )
        self._log_components = np.full(len(rho), -np.inf, dtype=float)

    @property
    def log_threshold(self) -> float:
        """Logarithm of the locked ``1 / alpha`` alarm threshold."""

        return float(np.log(1.0 / self.alpha))

    def update(self, nis_values: np.ndarray, degrees_of_freedom: int) -> bool:
        """Update from one or more bundle-level NIS values.

        Returns the absorbing alarm state. Values supplied after an alarm are
        intentionally ignored because the acquisition policy has switched.
        """

        if degrees_of_freedom <= 0:
            raise ValueError("degrees_of_freedom must be positive")
        if self.alarmed:
            return True

        rho = np.asarray(self.rho_grid, dtype=float)
        log_start_weight = -np.log(
            float(self.max_observations * len(self.rho_grid))
        )
        for nis in np.asarray(nis_values, dtype=float).reshape(-1):
            if self.observations >= self.max_observations:
                break
            if not np.isfinite(nis) or nis < 0.0:
                raise ValueError(f"invalid NIS value: {nis}")

            self.observations += 1
            log_lr = (
                -0.5 * degrees_of_freedom * np.log(rho)
                + 0.5 * (1.0 - 1.0 / rho) * nis
            )
            self._log_components = log_lr + np.logaddexp(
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


@dataclass
class QuantileMixtureEGate:
    """Finite-horizon mixture e-process for tail-threshold exceedances."""

    max_observations: int
    alpha: float = 0.05
    tail_prob_grid: tuple[float, ...] = (0.20, 0.10, 0.05, 0.02)
    inflation_grid: tuple[float, ...] = (1.5, 2.0, 4.0)
    observations: int = 0
    alarmed: bool = False
    alarm_observation: int | None = None
    max_log_e: float = 0.0
    _pairs: tuple[tuple[int, float, float], ...] = field(
        init=False, repr=False
    )
    _log_components: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_observations <= 0:
            raise ValueError("max_observations must be positive")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        probs = np.asarray(self.tail_prob_grid, dtype=float)
        if probs.ndim != 1 or len(probs) == 0:
            raise ValueError("tail_prob_grid must be a nonempty vector")
        if not np.isfinite(probs).all():
            raise ValueError(
                "tail_prob_grid must contain only finite values"
            )
        if np.any((probs <= 0.0) | (probs >= 1.0)):
            raise ValueError("tail probabilities must lie in (0, 1)")
        if len(set(float(value) for value in probs)) != len(probs):
            raise ValueError("tail probabilities must be unique")
        multipliers = np.asarray(self.inflation_grid, dtype=float)
        if multipliers.ndim != 1 or len(multipliers) == 0:
            raise ValueError("inflation_grid must be a nonempty vector")
        if not np.isfinite(multipliers).all():
            raise ValueError(
                "inflation_grid must contain only finite values"
            )
        if np.any(multipliers <= 1.0):
            raise ValueError("inflation multipliers must exceed one")

        pairs: list[tuple[int, float, float]] = []
        for index, probability in enumerate(probs):
            for multiplier in multipliers:
                alternative = float(probability * multiplier)
                if probability < alternative < 1.0:
                    pairs.append((index, float(probability), alternative))
        if not pairs:
            raise ValueError("no feasible probability/alternative pairs")
        self._pairs = tuple(pairs)
        self._log_components = np.full(len(self._pairs), -np.inf, dtype=float)

    @property
    def log_threshold(self) -> float:
        """Logarithm of the locked ``1 / alpha`` alarm threshold."""

        return float(np.log(1.0 / self.alpha))

    @property
    def component_count(self) -> int:
        """Number of feasible null/alternative components in the mixture."""

        return len(self._pairs)

    def one_step_log_factors(self, exceedances: np.ndarray) -> np.ndarray:
        """Return one log e-factor per locked probability pair."""

        values = np.asarray(exceedances, dtype=bool).reshape(-1)
        if len(values) != len(self.tail_prob_grid):
            raise ValueError(
                "one exceedance indicator is required per tail level"
            )
        factors = np.empty(len(self._pairs), dtype=float)
        for position, (index, probability, alternative) in enumerate(
            self._pairs
        ):
            if values[index]:
                factors[position] = np.log(alternative / probability)
            else:
                factors[position] = np.log(
                    (1.0 - alternative) / (1.0 - probability)
                )
        return factors

    def update_exceedances(self, exceedances: np.ndarray) -> bool:
        """Update using a row or matrix of threshold exceedances."""

        if self.alarmed:
            return True
        matrix = np.asarray(exceedances, dtype=bool)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.tail_prob_grid):
            raise ValueError(
                "exceedances must have shape (n, len(tail_prob_grid))"
            )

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
        """Convert scalar scores to exceedances, then update the gate."""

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
            raise ValueError(
                "thresholds must have shape (n, len(tail_prob_grid))"
            )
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
    """Return the exact mean of a Bernoulli likelihood-ratio e-factor.

    The public boundary explicitly requires a positive null probability; this
    rules out the undefined ``0 / 0`` corner that the frozen research helper
    never invokes.
    """

    if not (
        0.0 <= true_probability <= null_probability
        and 0.0 < null_probability < alternative_probability < 1.0
    ):
        raise ValueError(
            "require 0 <= true <= null < alternative < 1 and null > 0"
        )
    return float(
        true_probability * alternative_probability / null_probability
        + (1.0 - true_probability)
        * (1.0 - alternative_probability)
        / (1.0 - null_probability)
    )


__all__ = [
    "MixtureEGate",
    "QuantileMixtureEGate",
    "bernoulli_e_factor_expectation",
]
