# Artifact map

| Evidence question | Primary runner | Supporting code | Frozen protocol | Reference output/input |
|---|---|---|---|---|
| Contract conformance and mixed-component masks | `experiments/run_contract_conformance.py` | `src/epitwin/structural.py`, `tests/test_structural_contracts.py` | Deterministic specified-output audit; no stochastic protocol | `results/reference/contract_conformance` |
| Stochastic mixed-component routing and graph-declaration errors | `experiments/run_mixed_component_workload.py` | `src/epitwin/structural.py`, `tests/test_structural_extension_experiments.py` | `research/preregistrations/STRUCTURAL_ROUTING_EXTENSION_PROTOCOL.md` | `results/reference/mixed_component_workload` |
| Contract-registration and cached-route overhead | `experiments/run_structural_scaling.py` | `src/epitwin/structural.py`, `tests/test_structural_extension_experiments.py` | `research/preregistrations/STRUCTURAL_ROUTING_EXTENSION_PROTOCOL.md` | `results/reference/structural_scaling` |
| Equal-budget management | `experiments/run_tnsm_management_baselines.py` | `experiments/pilot_active_sync.py` | `research/preregistrations/TNSM_BASELINE_PREREGISTRATION.md` | `results/reference/tnsm_management_baselines` |
| Reporting overhead | `experiments/run_tnsm_variable_overhead.py` | `experiments/run_trace_packet_emulator.py` | `research/preregistrations/TNSM_VARIABLE_OVERHEAD_PREREGISTRATION.md` | `results/reference/tnsm_variable_overhead` |
| Multi-slice assurance | `experiments/run_tnsm_slice_service.py` | `experiments/run_trace_packet_emulator.py` | `research/preregistrations/TNSM_SLICE_SERVICE_PREREGISTRATION.md` | `results/reference/tnsm_slice_service_ols` |
| Objective-aligned acquisition | `experiments/run_top_venue_objective_benchmark.py` | `experiments/pilot_active_sync.py` | `research/preregistrations/TOP_VENUE_VALIDATION_PLAN.md` | `results/reference/top_venue_objective_benchmark` |
| Fresh-seed structural routing | `experiments/run_causal_reachability_confirmatory.py` | `experiments/run_causal_reachability_gate.py` | `research/preregistrations/EpiTwin_CAUSAL_REACHABILITY_FINAL_PREREG.md` | `results/reference/causal_reachability_final` |
| Robustness and scaling | `experiments/run_extended_evidence.py` | `experiments/sequential_e_gate.py` | `research/preregistrations/ROBUST_QUANTILE_GATE_PREREG.md` | `results/reference/extended_evidence` |
| 5G-LENA feasibility | `code/network_stack/run_5glena_campaign.py` | `code/network_stack/episync-nr-closed-loop.cc` | `research/preregistrations/NATIVE_AND_5GLENA_PLAN.md` | `data/frozen/5glena_pilot` |
| O-RAN protocol loop | `code/oran_xapp/episync_oran_xapp.py` | `code/oran_xapp/policy_core.py` | `research/preregistrations/ORAN_XAPP_PREREG.md` | Sanitized aggregates only; raw protocol captures are excluded |

Figure scripts read machine-generated CSV/JSON rather than values transcribed
from screenshots. The mapping above is the release-level index; individual
result manifests record exact script hashes and seed ranges. The frozen
5G-LENA pilot files are small redistributable inputs used by the released
figure renderer, not a substitute for a native ns-3 rerun.
