# Contributing

Contributions should preserve the scientific evidence boundary.

1. Create a focused branch and describe the affected claim or experiment.
2. Add or update a deterministic test for behavior changes.
3. Keep seeds, budgets, metrics, and negative results explicit.
4. Never overwrite `results/reference`; write new outputs to
   `results/generated`.
5. Document whether a baseline is native, source-faithful, adapted, or
   positioning-only.
6. Preserve existing file bytes and line endings when editing hash-locked
   experiment sources; `.gitattributes` disables automatic EOL conversion.
7. Run `python scripts/run_smoke.py --tests-only`,
   `python scripts/check_release.py`, and
   `python scripts/build_release_manifest.py --check` before opening a pull
   request.

Do not commit downloaded repositories, raw PCAPs, credentials, personal paths,
large checkpoints, or data whose redistribution rights are unclear.
