"""Anytime-valid sequential exploration gate for EpiSync.

The gate observes normalized innovations only from telemetry bundles that the
policy actually queried.  Under the calibrated diagonal-Gaussian null, each
bundle NIS is chi-square distributed.  For a variance-inflation alternative
rho > 1, the per-bundle likelihood ratio is

    exp[-d log(rho) / 2 + (1 - 1/rho) NIS / 2].

We mix this likelihood ratio over several fixed rho values and over every
possible change point in a finite run.  The resulting process starts at one
and is a nonnegative martingale under the null.  Therefore crossing 1/alpha
has probability at most alpha by Ville's inequality.  No result-dependent
threshold is fitted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MixtureEGate:
    """Finite-horizon mixture e-process with an absorbing alarm."""

    max_observations: int
    alpha: float = 0.05
    # Log-dense local alternatives are needed because the controller already
    # inflates its covariance after the declared shift; the residual change to
    # detect can therefore be mild rather than a gross outlier.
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
        if np.any(rho <= 1.0):
            raise ValueError("every variance-inflation alternative must exceed one")
        self._log_components = np.full(len(rho), -np.inf, dtype=float)

    @property
    def log_threshold(self) -> float:
        return float(np.log(1.0 / self.alpha))

    def update(self, nis_values: np.ndarray, degrees_of_freedom: int) -> bool:
        """Update from one or more bundle-level NIS values.

        Returns the absorbing alarm state after processing the observations.
        Values received after an alarm are ignored because the acquisition
        policy has already switched regimes.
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
