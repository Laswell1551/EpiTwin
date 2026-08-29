# TNSM actionability and systems-evidence synthesis protocol

Date specified: 2026-07-26  
Status: post-result synthesis of retained campaigns; not a preregistered confirmatory experiment

## Purpose and honesty boundary

This synthesis does not reopen any stopped method route and does not create a new significance claim. It consolidates outputs that were individually produced under locked protocols: the actionable-inflation development study, dual-evidence gate, disagreement-conditioned shadow gate, and corrected 12-UE 5G-LENA pilot. All failed gates and unfavorable baselines remain visible.

The scientific question is whether mismatch detection alone justifies a fixed exploration response. The permitted conclusion is diagnostic: detector activation, policy intervention, and downstream task benefit are distinct evidence layers. The synthesis cannot claim a successful online actionability selector, native O-RAN performance, or SOTA.

## Figure A: 12-UE 5G-LENA systems atlas

Source: all 80 seed-level `summary_*.csv` files in `baseline_runs/5glena_closed_loop/pilot_v2/`.

- Methods: AoI, EFE, EpiSync-E, fixed reserve-one, full-state oracle, round robin, maximum uncertainty, and pure VoI.
- Workloads: nominal and mixed load/radio shift.
- Query budget: three reports per 20-ms epoch.
- Panels, fixed in this order: deadline-miss rate, task goodput/s, decision regret, and p95 report RTT.
- Marks: open nominal, filled mixed; mean and 95% t interval over five paired seeds.
- Table: mixed-workload means for miss rate, goodput, regret, p95 report RTT, p95 task delay, flow loss, and control bytes.
- Required disclosure: five-seed corrected pilot; all EpiSync-E gates remain silent; EpiSync-E and pure VoI are identical; no favorable superiority claim.

## Figure B: actionability falsification atlas

Sources: seed-level controlled, RAN, and packet runs from the three stopped routes.

Rows:

1. actionable variance inflation;
2. dual-evidence gate;
3. disagreement-conditioned shadow gate.

Task columns:

1. controlled shift, budget 2;
2. controlled shift, budget 3;
3. controlled shift, budget 4;
4. RAN throughput opportunity;
5. RAN service urgency;
6. packet load/interference shift.

For each seed, compute relative regret improvement over pure VoI as `100*(pure-target)/pure`; positive favors the route. Report the paired-seed mean and 95% t interval. Do not pool seeds across routes.

Additional panels:

- intervention activity: total robust switches for inflation and total reserve slots for the two sequential gates;
- evidence ceiling: maximum observed actionability log-e versus the locked `log(40)` threshold for the two sequential gates;
- gate matrix: the pass/fail statuses already stored in each route's `gate_decision.json`.

The caption must state that the atlas is a post-result synthesis of separately preregistered negative studies and that confidence intervals are descriptive.

## QA and integration gates

1. Every figure/table value traces to retained CSV/JSON inputs.
2. The 5G-LENA source set contains exactly 80 unique method/workload/seed rows and five seeds per cell.
3. The actionability source set contains 300 rows per route and one-to-one seed pairing with pure VoI.
4. No final/unopened 5G-LENA seeds are executed.
5. Vector PDF/SVG, 300-dpi PNG, source CSVs, and SHA-256 manifests are produced.
6. Manuscript wording preserves the pilot/development and negative-result boundaries.
