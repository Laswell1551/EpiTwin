# Data and result policy

No downloaded dataset, raw packet capture, private network log, or trained
checkpoint is bundled in this release candidate.

## Controlled data

The main controlled simulator generates its state trajectories from fixed
seed schedules. No external data file is needed for the equal-budget
management smoke experiment.

## External RAN traces

Two CC BY 4.0 sources were used in trace-oriented development:

1. 6G-PATH RAN Kafka trace, Zenodo DOI 10.5281/zenodo.17092369.
2. OAI RAN KPM dataset, Zenodo DOI 10.5281/zenodo.17935683.

Download them from their original Zenodo records, retain the original license
and attribution, and place derived inputs under data/external/ran_traces as
described by data/README.md. The public Git repository excludes those files
to keep provenance and licensing explicit.

The RAN replay is observational. It does not provide a counterfactual action
path and therefore must not be described as native closed-loop evidence.

## Native network artifacts

Raw O-RAN PCAPs, gNB/UE logs, IP or MAC identifiers, Docker volumes, and ns-3
build trees are excluded. Publish only sanitized aggregate tables after
checking that no endpoint, subscriber, credential, or local path remains.

The sanitized phase-0 count and termination-window ledger used by Fig. 9(c)
is retained at `results/reference/oran_phase0_integrity/summary.json`. It
contains no packet payloads, endpoints, subscriber or node identifiers, or
local paths.

## Reference results

Small CSV, JSON, and Markdown artifacts used for manuscript audit are retained
under results/reference. They are immutable snapshots, not default output
directories. New executions must write under results/generated or an explicit
user-supplied directory.

Each retained result directory should contain, where available:

- raw paired rows;
- a summary table;
- paired statistical tests;
- a seed/source manifest;
- a QA JSON document.

Do not replace missing files with reconstructed values from a plot.

## Large files

Model weights, tensors, NPZ archives, external ZIPs, PCAPs, and third-party
repositories belong in an archival release (for example, Zenodo) or in Git
LFS only after their license and privacy status have been reviewed. They are
not suitable for the main source repository.
