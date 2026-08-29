"""Evaluate recent TMC and SAC synchronization baselines on WorldSync.

The TMC policy is the exact Algorithm-1 special case from Li et al., IEEE
TMC 2025: at every fixed-cardinality update round, synchronize the K twins
with greatest state-staleness length.  With equal-sized entity bundles this
is mathematically equivalent to a Top-K age policy; the explicit name and
provenance prevent the direct digital-twin comparator from being hidden under
the generic AoI label.

The SAC policy is a disclosed common-task adaptation of the learning mechanism
used by Li et al., IEEE TVT 2025.  It optimizes the same query actions as
EpiSync, with no semantic-factor, power, or compute-allocation variables.  It
is trained only on synthetic training rollouts and evaluated on disjoint seeds.
It must not be described as a native reproduction of the TVT system.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

from pilot_active_sync import (
    Config,
    choose_queries,
    env_params,
    gaussian_topm_boundary_risk,
    model_params,
    top_set,
)


METHODS = ("tmc2025_topk", "sac_common_task", "episync")


@dataclass(frozen=True)
class TrainConfig:
    transitions: int = 40_000
    warmup: int = 4_000
    episode_slots: int = 240
    batch_size: int = 256
    replay_capacity: int = 120_000
    hidden: int = 128
    learning_rate: float = 3e-4
    gamma: float = 0.985
    alpha: float = 0.08
    tau: float = 0.01
    gradient_clip: float = 5.0
    update_every: int = 4
    shaping_weight: float = 0.25
    training_seed: int = 730_031


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--transitions", type=int, default=0)
    parser.add_argument(
        "--output", type=Path, default=Path("results/recent_sync_baselines")
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 8)))


def masked_probabilities(logits: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    masked_logits = logits.masked_fill(~valid, -1e9)
    log_prob = F.log_softmax(masked_logits, dim=-1)
    prob = log_prob.exp() * valid.float()
    prob = prob / prob.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    log_prob = torch.where(valid, torch.log(prob.clamp_min(1e-12)), torch.zeros_like(prob))
    return prob, log_prob


class Actor(nn.Module):
    def __init__(self, state_dim: int, actions: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class Critic(nn.Module):
    def __init__(self, state_dim: int, actions: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int, actions: int):
        self.capacity = capacity
        self.state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.next_state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.valid = np.zeros((capacity, actions), dtype=bool)
        self.next_valid = np.zeros((capacity, actions), dtype=bool)
        self.size = 0
        self.cursor = 0

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        valid: np.ndarray,
        next_valid: np.ndarray,
    ) -> None:
        i = self.cursor
        self.state[i] = state
        self.action[i] = action
        self.reward[i] = reward
        self.next_state[i] = next_state
        self.done[i] = float(done)
        self.valid[i] = valid
        self.next_valid[i] = next_valid
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        idx = rng.integers(0, self.size, size=batch_size)
        return {
            "state": torch.from_numpy(self.state[idx]),
            "action": torch.from_numpy(self.action[idx]),
            "reward": torch.from_numpy(self.reward[idx]),
            "next_state": torch.from_numpy(self.next_state[idx]),
            "done": torch.from_numpy(self.done[idx]),
            "valid": torch.from_numpy(self.valid[idx]),
            "next_valid": torch.from_numpy(self.next_valid[idx]),
        }


class TrainingEnvironment:
    """Query-step MDP matching the controlled WorldSync dynamics."""

    def __init__(
        self, cfg: Config, episode_slots: int, seed: int, shaping_weight: float
    ):
        self.cfg = cfg
        self.episode_slots = episode_slots
        self.rng = np.random.default_rng(seed)
        self.weights = np.asarray(cfg.score_weights)
        self.obs_var = np.asarray(cfg.obs_var)
        self.shaping_weight = shaping_weight
        self.reset()

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self.scenario = "shift" if self.rng.random() < 0.5 else "stationary"
        self.budget = int(self.rng.integers(1, 5))
        k, d = self.cfg.entities, 3
        self.heterogeneity = self.rng.normal(0.0, [0.08, 0.05, 0.025], size=(k, d))
        self.true_state = np.maximum(
            self.rng.normal([2.5, 1.0, 0.45], [0.5, 0.3, 0.2], size=(k, d)), 0.0
        )
        self.mean = self.true_state + self.rng.normal(0.0, 0.25, size=(k, d))
        self.var = np.full((k, d), [0.18, 0.13, 0.09])
        self.ages = np.arange(k, dtype=int) % 5
        self.t = 0
        self.query_rank = 0
        self.queried = np.zeros(k, dtype=bool)
        self.obs_noise = self.rng.normal(0.0, np.sqrt(self.obs_var), size=(k, d))
        return self.observation(), ~self.queried

    def observation(self) -> np.ndarray:
        mean_scale = np.asarray([4.0, 2.0, 1.0])
        var_scale = np.asarray([0.7, 0.5, 0.4])
        score_mu = self.mean @ self.weights
        score_std = np.sqrt(np.maximum(self.var @ (self.weights * self.weights), 1e-9))
        return np.concatenate(
            [
                (self.mean / mean_scale).ravel(),
                (np.sqrt(self.var) / var_scale).ravel(),
                np.clip(self.ages / 12.0, 0.0, 3.0),
                self.queried.astype(float),
                score_mu / 6.0,
                score_std / 1.5,
                np.asarray(
                    [
                        (self.budget - self.query_rank) / 4.0,
                        self.budget / 4.0,
                        self.t / self.episode_slots,
                    ]
                ),
            ]
        ).astype(np.float32)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, np.ndarray]:
        if self.queried[action]:
            raise ValueError("SAC selected an already queried twin")
        risk_before = gaussian_topm_boundary_risk(
            self.mean, self.var, self.weights, self.cfg.selected
        )
        gain = self.var[action] / (self.var[action] + self.obs_var)
        observation = self.true_state[action] + self.obs_noise[action]
        self.mean[action] += gain * (observation - self.mean[action])
        self.var[action] = np.maximum((1.0 - gain) * self.var[action], 1e-10)
        self.queried[action] = True
        self.ages[action] = 0
        self.query_rank += 1
        risk_after = gaussian_topm_boundary_risk(
            self.mean, self.var, self.weights, self.cfg.selected
        )
        # Belief-only dense shaping improves credit assignment without exposing
        # hidden state.  The terminal term remains the actual decision regret.
        reward = self.shaping_weight * (risk_before - risk_after)
        done = False

        if self.query_rank >= self.budget:
            true_scores = self.true_state @ self.weights
            action_set = top_set(self.mean @ self.weights, self.cfg.selected)
            oracle_action = top_set(true_scores, self.cfg.selected)
            regret = max(
                0.0,
                float(np.sum(true_scores[oracle_action]) - np.sum(true_scores[action_set])),
            )
            reward -= regret
            selected_mask = np.zeros(self.cfg.entities)
            selected_mask[action_set] = 1.0
            a_env, b_env, q_env = env_params(self.scenario, self.t, self.episode_slots)
            a_model, b_model, q_model = model_params(
                self.scenario, self.t, self.episode_slots
            )
            process_noise = self.rng.normal(
                0.0, np.sqrt(q_env), size=(self.cfg.entities, 3)
            )
            service = np.column_stack(
                [0.48 * selected_mask, np.zeros(self.cfg.entities), 0.22 * selected_mask]
            )
            self.true_state = np.maximum(
                self.true_state * a_env
                + b_env
                + self.heterogeneity
                - service
                + process_noise,
                0.0,
            )
            self.mean = np.maximum(
                self.mean * a_model + b_model + self.heterogeneity - service, 0.0
            )
            self.var = self.var * (a_model * a_model) + q_model
            self.ages += 1
            self.t += 1
            done = self.t >= self.episode_slots
            if not done:
                self.budget = int(self.rng.integers(1, 5))
                self.query_rank = 0
                self.queried[:] = False
                self.obs_noise = self.rng.normal(
                    0.0, np.sqrt(self.obs_var), size=(self.cfg.entities, 3)
                )
        if done:
            # A terminal next state is never bootstrapped; a valid mask is
            # nevertheless supplied to keep tensor operations finite.
            return self.observation(), reward, True, np.ones(self.cfg.entities, dtype=bool)
        return self.observation(), reward, False, ~self.queried


def sac_update(
    actor: Actor,
    q1: Critic,
    q2: Critic,
    target1: Critic,
    target2: Critic,
    actor_optimizer: torch.optim.Optimizer,
    q_optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    cfg: TrainConfig,
) -> tuple[float, float, float]:
    state = batch["state"].float()
    action = batch["action"].long()
    reward = batch["reward"].float()
    next_state = batch["next_state"].float()
    done = batch["done"].float()
    valid = batch["valid"].bool()
    next_valid = batch["next_valid"].bool()

    with torch.no_grad():
        next_prob, next_log_prob = masked_probabilities(actor(next_state), next_valid)
        next_q = torch.minimum(target1(next_state), target2(next_state))
        next_v = (next_prob * (next_q - cfg.alpha * next_log_prob)).sum(dim=1)
        target = reward + cfg.gamma * (1.0 - done) * next_v
    q1_value = q1(state).gather(1, action[:, None]).squeeze(1)
    q2_value = q2(state).gather(1, action[:, None]).squeeze(1)
    critic_loss = F.mse_loss(q1_value, target) + F.mse_loss(q2_value, target)
    q_optimizer.zero_grad(set_to_none=True)
    critic_loss.backward()
    nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), cfg.gradient_clip)
    q_optimizer.step()

    prob, log_prob = masked_probabilities(actor(state), valid)
    with torch.no_grad():
        min_q = torch.minimum(q1(state), q2(state))
    actor_loss = (prob * (cfg.alpha * log_prob - min_q)).sum(dim=1).mean()
    actor_optimizer.zero_grad(set_to_none=True)
    actor_loss.backward()
    nn.utils.clip_grad_norm_(actor.parameters(), cfg.gradient_clip)
    actor_optimizer.step()

    with torch.no_grad():
        for target_parameter, parameter in zip(target1.parameters(), q1.parameters()):
            target_parameter.mul_(1.0 - cfg.tau).add_(parameter, alpha=cfg.tau)
        for target_parameter, parameter in zip(target2.parameters(), q2.parameters()):
            target_parameter.mul_(1.0 - cfg.tau).add_(parameter, alpha=cfg.tau)
    entropy = -(prob * log_prob).sum(dim=1).mean()
    return float(actor_loss.item()), float(critic_loss.item()), float(entropy.item())


def train_sac(cfg: TrainConfig, sync_cfg: Config) -> tuple[Actor, list[dict[str, float]]]:
    seed_everything(cfg.training_seed)
    env = TrainingEnvironment(
        sync_cfg, cfg.episode_slots, cfg.training_seed + 1, cfg.shaping_weight
    )
    state, valid = env.reset()
    state_dim = len(state)
    actor = Actor(state_dim, sync_cfg.entities, cfg.hidden)
    q1 = Critic(state_dim, sync_cfg.entities, cfg.hidden)
    q2 = Critic(state_dim, sync_cfg.entities, cfg.hidden)
    target1, target2 = copy.deepcopy(q1), copy.deepcopy(q2)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=cfg.learning_rate)
    q_optimizer = torch.optim.Adam(
        list(q1.parameters()) + list(q2.parameters()), lr=cfg.learning_rate
    )
    replay = ReplayBuffer(cfg.replay_capacity, state_dim, sync_cfg.entities)
    rng = np.random.default_rng(cfg.training_seed + 2)
    history: list[dict[str, float]] = []
    rolling_reward = 0.0
    window_actor: list[float] = []
    window_critic: list[float] = []
    window_entropy: list[float] = []

    for transition in range(1, cfg.transitions + 1):
        if transition <= cfg.warmup:
            action = int(rng.choice(np.flatnonzero(valid)))
        else:
            with torch.no_grad():
                logits = actor(torch.from_numpy(state)[None, :])
                prob, _ = masked_probabilities(logits, torch.from_numpy(valid)[None, :])
                action = int(rng.choice(sync_cfg.entities, p=prob[0].numpy()))
        next_state, reward, done, next_valid = env.step(action)
        replay.add(state, action, reward, next_state, done, valid, next_valid)
        rolling_reward += reward
        state, valid = next_state, next_valid
        if done:
            state, valid = env.reset()

        if (
            replay.size >= max(cfg.batch_size, cfg.warmup)
            and transition % cfg.update_every == 0
        ):
            losses = sac_update(
                actor,
                q1,
                q2,
                target1,
                target2,
                actor_optimizer,
                q_optimizer,
                replay.sample(cfg.batch_size, rng),
                cfg,
            )
            window_actor.append(losses[0])
            window_critic.append(losses[1])
            window_entropy.append(losses[2])

        if transition % 2_000 == 0:
            row = {
                "transition": float(transition),
                "mean_reward_per_transition": rolling_reward / 2_000,
                "actor_loss": float(np.mean(window_actor)) if window_actor else np.nan,
                "critic_loss": float(np.mean(window_critic)) if window_critic else np.nan,
                "policy_entropy": float(np.mean(window_entropy)) if window_entropy else np.nan,
            }
            history.append(row)
            print({"SAC": row}, flush=True)
            rolling_reward = 0.0
            window_actor.clear()
            window_critic.clear()
            window_entropy.clear()
    return actor.eval(), history


def policy_state(
    mean: np.ndarray,
    var: np.ndarray,
    ages: np.ndarray,
    queried: np.ndarray,
    remaining: int,
    budget: int,
    t: int,
    horizon: int,
    weights: np.ndarray,
) -> np.ndarray:
    mean_scale = np.asarray([4.0, 2.0, 1.0])
    var_scale = np.asarray([0.7, 0.5, 0.4])
    score_mu = mean @ weights
    score_std = np.sqrt(np.maximum(var @ (weights * weights), 1e-9))
    return np.concatenate(
        [
            (mean / mean_scale).ravel(),
            (np.sqrt(var) / var_scale).ravel(),
            np.clip(ages / 12.0, 0.0, 3.0),
            queried.astype(float),
            score_mu / 6.0,
            score_std / 1.5,
            np.asarray([remaining / 4.0, budget / 4.0, t / horizon]),
        ]
    ).astype(np.float32)


@torch.no_grad()
def sac_query_set(
    actor: Actor,
    mean: np.ndarray,
    var: np.ndarray,
    ages: np.ndarray,
    true_state: np.ndarray,
    obs_noise: np.ndarray,
    obs_var: np.ndarray,
    weights: np.ndarray,
    budget: int,
    t: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    queried = np.zeros(len(mean), dtype=bool)
    order: list[int] = []
    for rank in range(budget):
        state = policy_state(
            mean, var, ages, queried, budget - rank, budget, t, horizon, weights
        )
        valid = ~queried
        logits = actor(torch.from_numpy(state)[None, :])
        prob, _ = masked_probabilities(logits, torch.from_numpy(valid)[None, :])
        idx = int(torch.argmax(prob[0]).item())
        gain = var[idx] / (var[idx] + obs_var)
        observation = true_state[idx] + obs_noise[idx]
        mean[idx] += gain * (observation - mean[idx])
        var[idx] = np.maximum((1.0 - gain) * var[idx], 1e-10)
        ages[idx] = 0
        queried[idx] = True
        order.append(idx)
    return mean, var, np.asarray(order, dtype=int)


def tmc_query_set(
    mean: np.ndarray,
    var: np.ndarray,
    ages: np.ndarray,
    true_state: np.ndarray,
    obs_noise: np.ndarray,
    obs_var: np.ndarray,
    budget: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    available = np.ones(len(mean), dtype=bool)
    order: list[int] = []
    for _ in range(budget):
        # TMC 2025 Eq. (10) award; monotonic in state-staleness length.
        award = ages * (ages + 1.0) / 2.0
        idx = int(np.argmax(np.where(available, award, -np.inf)))
        gain = var[idx] / (var[idx] + obs_var)
        observation = true_state[idx] + obs_noise[idx]
        mean[idx] += gain * (observation - mean[idx])
        var[idx] = np.maximum((1.0 - gain) * var[idx], 1e-10)
        ages[idx] = 0
        available[idx] = False
        order.append(idx)
    return mean, var, np.asarray(order, dtype=int)


def evaluate_run(
    cfg: Config,
    method: str,
    budget: int,
    scenario: str,
    seed: int,
    actor: Actor,
) -> dict[str, float | int | str]:
    rng = np.random.default_rng(seed)
    k, m, d = cfg.entities, cfg.selected, 3
    weights = np.asarray(cfg.score_weights)
    obs_var = np.asarray(cfg.obs_var)
    heterogeneity = rng.normal(0.0, [0.08, 0.05, 0.025], size=(k, d))
    true_state = np.maximum(
        rng.normal([2.5, 1.0, 0.45], [0.5, 0.3, 0.2], size=(k, d)), 0.0
    )
    mean = true_state + rng.normal(0.0, 0.25, size=(k, d))
    var = np.full((k, d), [0.18, 0.13, 0.09])
    ages = np.arange(k, dtype=int) % 5
    rr_cursor = 0
    sums = {
        "decision_regret": 0.0,
        "oracle_reward": 0.0,
        "agreement": 0.0,
        "overlap": 0.0,
        "state_mse": 0.0,
        "score_mse": 0.0,
        "pre_regret": 0.0,
        "post_regret": 0.0,
    }
    count = pre_count = post_count = 0

    for t in range(cfg.horizon):
        obs_noise = rng.normal(0.0, np.sqrt(obs_var), size=(k, d))
        random_priority = rng.random(k)  # preserves common RNG consumption
        a_model, b_model, q_model = model_params(scenario, t, cfg.horizon)
        if method == "episync":
            mean, var, _, rr_cursor = choose_queries(
                "episync",
                budget,
                mean,
                var,
                ages,
                rr_cursor,
                true_state,
                obs_noise,
                random_priority,
                obs_var,
                weights,
                m,
                exploration_queries=1,
                rollout_model=(a_model, b_model, q_model, heterogeneity),
            )
        elif method == "tmc2025_topk":
            mean, var, _ = tmc_query_set(
                mean, var, ages, true_state, obs_noise, obs_var, budget
            )
        elif method == "sac_common_task":
            mean, var, _ = sac_query_set(
                actor,
                mean,
                var,
                ages,
                true_state,
                obs_noise,
                obs_var,
                weights,
                budget,
                t,
                cfg.horizon,
            )
        else:
            raise ValueError(method)

        true_scores = true_state @ weights
        predicted_scores = mean @ weights
        control_action = top_set(predicted_scores, m)
        oracle_action = top_set(true_scores, m)
        oracle_reward = float(np.sum(true_scores[oracle_action]))
        regret = max(0.0, oracle_reward - float(np.sum(true_scores[control_action])))
        if t >= cfg.burn_in:
            sums["decision_regret"] += regret
            sums["oracle_reward"] += oracle_reward
            sums["agreement"] += float(
                np.array_equal(np.sort(control_action), np.sort(oracle_action))
            )
            sums["overlap"] += len(np.intersect1d(control_action, oracle_action)) / m
            sums["state_mse"] += float(np.mean((mean - true_state) ** 2))
            sums["score_mse"] += float(np.mean((predicted_scores - true_scores) ** 2))
            count += 1
            if t < cfg.horizon // 2:
                sums["pre_regret"] += regret
                pre_count += 1
            else:
                sums["post_regret"] += regret
                post_count += 1

        selected_mask = np.zeros(k)
        selected_mask[control_action] = 1.0
        a_env, b_env, q_env = env_params(scenario, t, cfg.horizon)
        process_noise = rng.normal(0.0, np.sqrt(q_env), size=(k, d))
        service = np.column_stack(
            [0.48 * selected_mask, np.zeros(k), 0.22 * selected_mask]
        )
        true_state = np.maximum(
            true_state * a_env + b_env + heterogeneity - service + process_noise, 0.0
        )
        mean = np.maximum(mean * a_model + b_model + heterogeneity - service, 0.0)
        var = var * (a_model * a_model) + q_model
        ages += 1

    return {
        "scenario": scenario,
        "method": method,
        "budget": budget,
        "seed": seed,
        "decision_regret": sums["decision_regret"] / count,
        "normalized_regret_pct": 100.0
        * sums["decision_regret"]
        / max(sums["oracle_reward"], 1e-12),
        "exact_action_agreement": sums["agreement"] / count,
        "top_m_overlap": sums["overlap"] / count,
        "state_mse": sums["state_mse"] / count,
        "score_mse": sums["score_mse"] / count,
        "pre_shift_regret": sums["pre_regret"] / max(pre_count, 1),
        "post_shift_regret": sums["post_regret"] / max(post_count, 1),
        "telemetry_bundles_per_slot": budget,
    }


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = (
        "decision_regret",
        "normalized_regret_pct",
        "exact_action_agreement",
        "top_m_overlap",
        "state_mse",
        "score_mse",
        "pre_shift_regret",
        "post_shift_regret",
    )
    rows: list[dict[str, float | int | str]] = []
    for (scenario, method, budget), group in runs.groupby(
        ["scenario", "method", "budget"], sort=True
    ):
        row: dict[str, float | int | str] = {
            "scenario": scenario,
            "method": method,
            "budget": int(budget),
            "seeds": len(group),
        }
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            half = stats.t.ppf(0.975, len(values) - 1) * stats.sem(values)
            row[metric] = float(values.mean())
            row[f"{metric}_ci95"] = float(half)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_tests(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario, budget), group in runs.groupby(["scenario", "budget"]):
        epi = group[group.method == "episync"][["seed", "decision_regret"]].rename(
            columns={"decision_regret": "episync"}
        )
        for baseline in ("tmc2025_topk", "sac_common_task"):
            base = group[group.method == baseline][["seed", "decision_regret"]].rename(
                columns={"decision_regret": "baseline"}
            )
            paired = base.merge(epi, on="seed", validate="one_to_one")
            delta = paired.baseline.to_numpy() - paired.episync.to_numpy()
            half = stats.t.ppf(0.975, len(delta) - 1) * stats.sem(delta)
            test = stats.ttest_rel(paired.baseline, paired.episync)
            rows.append(
                {
                    "scenario": scenario,
                    "budget": int(budget),
                    "baseline": baseline,
                    "paired_seeds": len(delta),
                    "baseline_minus_episync": float(delta.mean()),
                    "ci95_low": float(delta.mean() - half),
                    "ci95_high": float(delta.mean() + half),
                    "p_two_sided": float(test.pvalue),
                }
            )
    result = pd.DataFrame(rows)
    result["holm_p_within_baseline"] = np.nan
    for baseline, indices in result.groupby("baseline").groups.items():
        ordered = sorted(indices, key=lambda i: result.loc[i, "p_two_sided"])
        running = 0.0
        for rank, idx in enumerate(ordered):
            adjusted = min(1.0, (len(ordered) - rank) * result.loc[idx, "p_two_sided"])
            running = max(running, adjusted)
            result.loc[idx, "holm_p_within_baseline"] = running
    return result


def main() -> None:
    args = parse_args()
    quick = args.quick
    sync_cfg = Config(
        seeds=4 if quick else 20,
        horizon=500 if quick else 1800,
        burn_in=80 if quick else 200,
        budgets=(1, 2, 3, 4),
    )
    train_cfg = TrainConfig(
        transitions=(args.transitions or (5_000 if quick else 40_000)),
        warmup=500 if quick else 4_000,
        episode_slots=100 if quick else 240,
        batch_size=128 if quick else 256,
        replay_capacity=20_000 if quick else 120_000,
    )
    root = Path(__file__).resolve().parents[1]
    output = (root / args.output).resolve()
    if quick:
        output = output.with_name(output.name + "_quick")
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    actor, history = train_sac(train_cfg, sync_cfg)
    torch.save(
        {
            "state_dict": actor.state_dict(),
            "state_dim": actor.net[0].in_features,
            "actions": sync_cfg.entities,
            "hidden": train_cfg.hidden,
        },
        output / "sac_policy.pt",
    )
    pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)

    rows = []
    total = len(sync_cfg.scenarios) * len(sync_cfg.budgets) * sync_cfg.seeds * len(METHODS)
    completed = 0
    for scenario_idx, scenario in enumerate(sync_cfg.scenarios):
        for budget in sync_cfg.budgets:
            for seed_idx in range(sync_cfg.seeds):
                shared_seed = 9_300_000 + 100_000 * scenario_idx + seed_idx
                for method in METHODS:
                    rows.append(
                        evaluate_run(sync_cfg, method, budget, scenario, shared_seed, actor)
                    )
                    completed += 1
            print(
                f"evaluation {completed}/{total}: scenario={scenario}, budget={budget}",
                flush=True,
            )
    runs = pd.DataFrame(rows)
    summary = summarize(runs)
    tests = paired_tests(runs)
    runs.to_csv(output / "runs.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    tests.to_csv(output / "paired_tests.csv", index=False)
    manifest = {
        "status": "completed",
        "tmc_baseline": {
            "label": "exact Algorithm-1 special case",
            "source": "IEEE TMC 2025, DOI 10.1109/TMC.2024.3455357",
            "equal_bundle_consequence": "Top-K staleness equals Top-K AoI ordering",
        },
        "sac_baseline": {
            "label": "common-task mechanism adaptation; not native TVT reproduction",
            "source": "IEEE TVT 2025, DOI 10.1109/TVT.2025.3548844",
            "action_space": "which entity telemetry bundle to synchronize",
            "omitted_native_actions": "semantic extraction, power, and compute allocation",
            "training_seed": train_cfg.training_seed,
            "evaluation_seed_family": "9300000 + scenario offset + repeat",
        },
        "train_config": asdict(train_cfg),
        "evaluation_config": asdict(sync_cfg),
        "elapsed_seconds": time.time() - started,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary[["scenario", "method", "budget", "decision_regret"]].to_string(index=False))
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
