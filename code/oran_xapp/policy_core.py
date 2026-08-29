"""Platform-independent decision-centric policy core for the O-RAN xApp."""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, pi, sqrt
from typing import Iterable

import numpy as np


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def positive_part_expectation(
    mean: float, standard_deviation: float, boundary: float, upper: bool
) -> float:
    standard_deviation = max(float(standard_deviation), 1e-12)
    z = (mean - boundary) / standard_deviation
    density = exp(-0.5 * z * z) / sqrt(2.0 * pi)
    if upper:
        return standard_deviation * density + (mean - boundary) * _normal_cdf(z)
    return standard_deviation * density + (boundary - mean) * _normal_cdf(-z)


@dataclass
class EntityBelief:
    mean: float = 0.0
    variance: float = 1.0
    last_observed_epoch: int = -1


class EpiSyncOranPolicy:
    """Sequential top-m telemetry selector and quota decision rule."""

    def __init__(
        self,
        entity_ids: Iterable[int],
        query_budget: int,
        selected_for_high_quota: int,
        observation_variance: float,
        process_variance: float,
    ) -> None:
        self.entity_ids = tuple(int(value) for value in entity_ids)
        if not self.entity_ids:
            raise ValueError("at least one entity is required")
        if not 0 < query_budget <= len(self.entity_ids):
            raise ValueError("invalid query budget")
        if not 0 < selected_for_high_quota <= len(self.entity_ids):
            raise ValueError("invalid top-m action size")
        if observation_variance <= 0.0 or process_variance < 0.0:
            raise ValueError("variances must be nonnegative and observation positive")
        self.query_budget = int(query_budget)
        self.selected_for_high_quota = int(selected_for_high_quota)
        self.observation_variance = float(observation_variance)
        self.process_variance = float(process_variance)
        self.beliefs = {entity: EntityBelief() for entity in self.entity_ids}
        self.epoch = 0

    def predict(self) -> None:
        for belief in self.beliefs.values():
            belief.variance += self.process_variance
        self.epoch += 1

    def update(self, entity_id: int, score: float) -> float:
        belief = self.beliefs[int(entity_id)]
        prior_mean = belief.mean
        prior_variance = belief.variance
        innovation = float(score) - prior_mean
        gain = prior_variance / (prior_variance + self.observation_variance)
        belief.mean = prior_mean + gain * innovation
        belief.variance = max(
            1e-12, (1.0 - gain) * prior_variance
        )
        belief.last_observed_epoch = self.epoch
        return innovation / sqrt(prior_variance + self.observation_variance)

    def action_entities(self) -> tuple[int, ...]:
        ordered = sorted(
            self.entity_ids,
            key=lambda entity: (self.beliefs[entity].mean, -entity),
            reverse=True,
        )
        return tuple(ordered[: self.selected_for_high_quota])

    def query_values(self) -> dict[int, float]:
        if self.selected_for_high_quota == len(self.entity_ids):
            return {
                entity: self.beliefs[entity].variance
                for entity in self.entity_ids
            }
        action = set(self.action_entities())
        excluded = [entity for entity in self.entity_ids if entity not in action]
        weakest_selected = min(self.beliefs[entity].mean for entity in action)
        strongest_excluded = max(self.beliefs[entity].mean for entity in excluded)
        values: dict[int, float] = {}
        for entity in self.entity_ids:
            belief = self.beliefs[entity]
            update_variance = belief.variance**2 / (
                belief.variance + self.observation_variance
            )
            update_standard_deviation = sqrt(max(update_variance, 1e-12))
            if entity in action:
                value = positive_part_expectation(
                    belief.mean,
                    update_standard_deviation,
                    strongest_excluded,
                    upper=False,
                )
            else:
                value = positive_part_expectation(
                    belief.mean,
                    update_standard_deviation,
                    weakest_selected,
                    upper=True,
                )
            values[entity] = value
        return values

    def query_entities(self) -> tuple[int, ...]:
        values = self.query_values()
        ordered = sorted(
            self.entity_ids,
            key=lambda entity: (values[entity], -entity),
            reverse=True,
        )
        return tuple(ordered[: self.query_budget])

    def quota_map(
        self,
        low_maximum: int,
        high_maximum: int,
    ) -> dict[int, int]:
        high = set(self.action_entities())
        return {
            entity: int(high_maximum if entity in high else low_maximum)
            for entity in self.entity_ids
        }

