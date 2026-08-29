# Baseline adapters

Adapters translate the common WorldSync telemetry interface into third-party native inputs without editing external baseline source.

## Current

- `export_sefa_dataset.py`: converts the trajectory-safe NPZ into SEFA's official preprocessed `.pt` tensor layout.
- `smoke_train_sefa.py`: verifies the official SEFA model can train and acquire
  features on the adapted task. It is deliberately tiny and must not be
  reported as a paper result.
- `run_sefa_experiment.py`: resumable CUDA training and sequential
  cost/regret evaluation using the official SEFA model. Each run records the
  upstream revision, compatibility patch, effective Monte Carlo counts,
  validation adaptation, seed, device, and data size.
- `analyze_sefa_repeats.py`: aggregates only completed repeat outputs and
  refuses to report before the requested repeat count exists; supports C1 and
  C9 families.
- `run_episync_feature_experiment.py`: training-only Gaussian common-task
  EpiSync adapter with a global score-uncertainty safeguard followed by exact
  one-step top-\(m\) value of information per byte.
- `run_xairank_gxi_experiment.py`: CUDA adapter that trains a masked
  WorldSync predictor, derives local gradient-times-input rankings, and
  imports the unmodified official XAI-Rank decision Transformer to learn
  sequential acquisition. Outputs are explicitly labeled common-task
  XAI-Rank-GxI adaptations.
- `run_aaco_worldsync_experiment.py`: CPU adapter using the public ICML 2024
  AACO kNN conditional estimator, nongreedy subset search, and within-subset
  one-feature ordering with WorldSync decision regret and byte costs.
- `analyze_common_feature_comparison.py`: refuses analysis unless all five
  method families contain the ten registered seeds and pass row, utility,
  scenario, and budget gates. It computes feature-count and interpolation-only
  byte-matched effects with 95% confidence intervals, paired two-sided tests,
  and Holm correction.
- `../experiments/run_common_feature_10seed_extension.ps1`: runs the five
  pre-registered extension seeds for EpiSync-feature, SEFA-C1/C9, and
  XAI-Rank-GxI without changing the locked configurations.
- `../experiments/run_aaco_repeats.ps1`: runs the ten registered AACO
  adaptations against the matching masked-predictor checkpoints.
- `../experiments/qa_common_feature_10seed.py`: verifies all 50 run artifacts,
  stderr logs, evaluation-subset identity, and byte-matched outputs.

The full `worldsync_feature_v1` export contains 72,000/12,000/24,000
train/validation/test rows, 36 continuous telemetry features, 220 top-3 action
classes, and per-feature byte costs. Splits use independent trajectory seeds.

## Required next adapters

- ActiveDT: map entity-feature observations to discrete observation modalities and preserve epistemic/pragmatic terms.
- CostRL/AA-POMDP: implement sequential acquisition actions and top-\(m\) network task actions in one environment.
- MEAN reproduction: map maximum twin deviation to entity/feature/representation queries without mobility when comparing only synchronization selection.

Each adapter must record source revision, native environment, changed assumptions, tuning budget, and whether the result is native reproduction or problem-specific adaptation.
