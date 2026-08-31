from experiments.run_mixed_component_workload import (
    make_contract_bundle,
    simulate,
)
from experiments.run_structural_scaling import (
    build_scaling_graph,
    edge_count,
    proposal_for,
    register_benchmark_contract,
)
from epitwin import route_response_contract


def test_stochastic_mixed_component_identities() -> None:
    bundle = make_contract_bundle()
    rows = {
        policy: simulate(26090100, policy, bundle)
        for policy in (
            "baseline",
            "alarm_only",
            "sr_decomposable",
            "sr_atomic",
            "sr_missing_a3",
            "sr_spurious_a2",
        )
    }
    assert rows["sr_decomposable"]["active_mask"] == "1/0/1"
    assert rows["sr_atomic"]["active_mask"] == "0/0/0"
    assert rows["sr_missing_a3"]["active_mask"] == "1/0/0"
    assert rows["sr_spurious_a2"]["active_mask"] == "1/1/1"
    assert (
        rows["sr_decomposable"]["loss_trajectory_sha256"]
        == rows["alarm_only"]["loss_trajectory_sha256"]
    )
    assert (
        rows["sr_atomic"]["loss_trajectory_sha256"]
        == rows["baseline"]["loss_trajectory_sha256"]
    )
    assert rows["alarm_only"]["unsupported_operations"] == 100
    assert rows["sr_decomposable"]["unsupported_operations"] == 0
    assert rows["sr_spurious_a2"]["unsupported_operations"] == 100
    assert (
        rows["sr_spurious_a2"]["loss_trajectory_sha256"]
        == rows["sr_decomposable"]["loss_trajectory_sha256"]
    )
    assert (
        rows["sr_missing_a3"]["post_shift_mean_loss"]
        > rows["sr_decomposable"]["post_shift_mean_loss"]
    )


def test_scaling_graph_and_cached_route() -> None:
    graph = build_scaling_graph(100, 3, version="test-scale")
    assert len(graph.node_types) == 100
    assert edge_count(graph) == 101
    contract = register_benchmark_contract(graph, 3, "test-response")
    decision = route_response_contract(
        {contract.response_id: contract},
        proposal_for(contract),
        alarm_active=True,
    )
    assert tuple(decision.component_masks.values()) == (1, 1, 1)
