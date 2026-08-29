# Experiment index

The experiment directory intentionally preserves the flat filenames used by
the validated research worktree. Moving the modules would change Python import
and project-root behavior, so organization is provided by this index.

## Core

- pilot_active_sync.py: controlled simulator and shared acquisition policies.
- sequential_e_gate.py: Gaussian innovation mixture e-process.
- robust_quantile_gate.py: predictable quantile-exceedance e-process.

## Main TNSM evidence

- run_tnsm_management_baselines.py
- run_tnsm_variable_overhead.py
- run_tnsm_slice_service.py
- run_top_venue_objective_benchmark.py
- run_recent_main_baselines.py

## Structural and mismatch evidence

- run_causal_reachability_gate.py
- run_causal_reachability_confirmatory.py
- run_sequential_gate_validation.py
- run_robust_quantile_gate_stress.py
- run_robust_quantile_gate_confirmatory.py
- run_disagreement_actionability_gate.py
- run_dual_evidence_gate.py
- run_actionable_inflation_gate.py

## Trace and robustness evidence

- run_trace_packet_emulator.py
- run_ran_trace_replay.py
- run_extended_evidence.py
- run_reviewer_focus_ablation.py

## Plotting

The render_tnsm_* scripts are the current journal renderers. Older make_*
scripts are retained only where they create supplementary or diagnostic
artifacts used by the evidence ledger. Plotting scripts must consume CSV/JSON
source data and must not embed invented values.

## Tests

Run:

    python -m unittest discover -s experiments -p "test_*.py" -v

The tests cover robust e-factors, structural routing, switchback semantics, and
slice-service invariants.
