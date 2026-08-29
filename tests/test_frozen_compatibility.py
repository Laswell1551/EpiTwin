"""Compatibility checks against the byte-frozen experiment mechanisms."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import numpy as np

from epitwin import (
    MixtureEGate,
    QuantileMixtureEGate,
    bernoulli_e_factor_expectation,
    route_structural_policy,
)


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
FROZEN_HASHES = {
    "sequential_e_gate.py": (
        "9c6da312f84fd85628d54cbf535b8263cc5748fb59797cefd4d046912d8b3149"
    ),
    "robust_quantile_gate.py": (
        "092c7300a4e52e229a4ed5317f738a8ca7dd4578365a5b5f82e91c41c4e7fcf4"
    ),
    "run_causal_reachability_gate.py": (
        "61e204efdbb32e3fdfa26c889c6ae5d38ed920b1f343196fc613a9fd691427fb"
    ),
}


def _load_module(filename: str, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, EXPERIMENTS / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_frozen_route() -> tuple[dict[str, int], object]:
    path = EXPERIMENTS / "run_causal_reachability_gate.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "CAUSAL_EDGES"
            for target in node.targets
        ):
            selected.append(node)
        if isinstance(node, ast.FunctionDef) and node.name == "route":
            selected.append(node)
    namespace: dict[str, object] = {}
    exec(compile(ast.Module(selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["CAUSAL_EDGES"], namespace["route"]


def _assert_gate_state_equal(left: object, right: object) -> None:
    for attribute in (
        "observations",
        "alarmed",
        "alarm_observation",
        "max_log_e",
    ):
        assert getattr(left, attribute) == getattr(right, attribute)
    np.testing.assert_array_equal(
        getattr(left, "_log_components"),
        getattr(right, "_log_components"),
    )


def test_frozen_experiment_hashes_are_unchanged() -> None:
    for filename, expected in FROZEN_HASHES.items():
        observed = hashlib.sha256((EXPERIMENTS / filename).read_bytes()).hexdigest()
        assert observed == expected


def test_variance_gate_matches_frozen_implementation_step_by_step() -> None:
    frozen = _load_module("sequential_e_gate.py", "_epitwin_frozen_sequential")
    public_gate = MixtureEGate(12, alpha=0.1, rho_grid=(1.02, 1.2, 2.0))
    frozen_gate = frozen.MixtureEGate(
        12, alpha=0.1, rho_grid=(1.02, 1.2, 2.0)
    )
    for values in (
        np.array([0.1, 1.0]),
        np.array([4.0]),
        np.array([10.0, 30.0]),
        np.array([1000.0]),
    ):
        assert public_gate.update(values, 2) == frozen_gate.update(values, 2)
        _assert_gate_state_equal(public_gate, frozen_gate)


def test_quantile_gate_matches_frozen_implementation_on_both_paths() -> None:
    frozen = _load_module("robust_quantile_gate.py", "_epitwin_frozen_quantile")
    public_gate = QuantileMixtureEGate(20, alpha=0.1)
    frozen_gate = frozen.QuantileMixtureEGate(20, alpha=0.1)
    rows = np.array(
        [
            [False, False, False, False],
            [True, False, False, False],
            [True, True, False, False],
        ]
    )
    assert public_gate.update_exceedances(rows) == frozen_gate.update_exceedances(rows)
    _assert_gate_state_equal(public_gate, frozen_gate)

    thresholds = np.array([1.0, 1.5, 2.0, 2.5])
    scores = np.array([0.5, 1.2, 2.2, 3.0])
    assert public_gate.update_scores(scores, thresholds) == frozen_gate.update_scores(
        scores, thresholds
    )
    _assert_gate_state_equal(public_gate, frozen_gate)


def test_bernoulli_expectation_matches_frozen_valid_domain() -> None:
    frozen = _load_module("robust_quantile_gate.py", "_epitwin_frozen_expectation")
    for null_probability in (0.2, 0.1, 0.05, 0.02):
        for multiplier in (1.5, 2.0, 4.0):
            alternative = null_probability * multiplier
            if alternative >= 1.0:
                continue
            for true_probability in (0.0, null_probability / 2, null_probability):
                assert bernoulli_e_factor_expectation(
                    true_probability, null_probability, alternative
                ) == frozen.bernoulli_e_factor_expectation(
                    true_probability, null_probability, alternative
                )


def test_structural_routes_match_frozen_helper() -> None:
    edges, frozen_route = _load_frozen_route()
    assert edges == {"controlled": 2, "packet": 1, "ran": 0}
    for domain in edges:
        for label in (
            "voi_only",
            "egate",
            "fixed",
            "efe",
            "round_robin",
            "causal",
        ):
            assert route_structural_policy(domain, label) == frozen_route(
                domain, label
            )
