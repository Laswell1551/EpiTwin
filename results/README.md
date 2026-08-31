# Results directory

- reference/: immutable, small machine-readable artifacts retained for audit.
- generated/: local outputs from new runs; ignored by Git.

Never write a new experiment into reference. Compare regenerated files against
reference using manifests and primary-key joins, not row order or values read
from plots.

`reference/contract_conformance` is the release's deterministic nine-case
baseline. Regenerate it into a scratch `--out` directory and compare its CSV
and manifest before replacing the retained reference in a future release.

`reference/mixed_component_workload` contains 1,200 run-level rows from 200
paired seeds across the baseline, alarm-only, decomposable, atomic,
missing-edge, and spurious-edge routes. `reference/structural_scaling`
contains the single-workstation registration/routing microbenchmark. Both are
bound to `research/preregistrations/STRUCTURAL_ROUTING_EXTENSION_PROTOCOL.md`
and include machine-readable QA and source hashes.
