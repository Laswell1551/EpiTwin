# Public-release checklist

## Blocking legal and metadata decisions

- [x] Replace the pending `LICENSE` file with the approved license text.
- [x] Confirm the copyright holder wording.
- [x] Add the same license metadata to `pyproject.toml` and `CITATION.cff`.
- [x] Add the final public repository URL to `CITATION.cff` and
      `[project.urls]` in `pyproject.toml`.
- [ ] Add the paper DOI only after it exists.

## Code and environment

- [x] Separate release directory from the research worktree.
- [x] Exclude caches, backups, generated LaTeX products, and nested Git trees.
- [x] Split core, development, and optional ML requirements.
- [x] Remove local absolute paths from the release copy.
- [x] Correct project-root discovery in adapters and 5G-LENA utilities.
- [x] Add platform-independent public-API, unit, and theory checks.
- [x] Add a clean-release scanner and CI workflow.
- [x] Define the source-distribution and wheel boundary explicitly.

## Third-party boundary

- [x] Record eight audited upstream URLs, full Git revisions, observed license
      evidence, and `vendor=no` decisions in `third_party/registry.yaml` and
      `third_party/revisions.lock`.
- [x] Mark repositories without an explicit license as `NOASSERTION`; do not
      infer a license from publication venue, Git hosting, or source style.
- [x] Distribute only the first-party SEFA and O-RAN compatibility patches, not
      upstream source trees.
- [x] Exclude nested `.git` directories, `.env` files, model weights, and
      third-party build products.
- [x] Make the release audit reject an incomplete registry, vendored payload,
      unexpected patch, non-locked revision, or absolute path in a patch.

## Evidence and data

- [x] Preserve fixed seed schedules and manifests.
- [x] Retain negative and identity results.
- [x] Mark adapter versus native evidence explicitly.
- [x] Exclude external datasets, raw PCAPs, and network logs.
- [x] Document dataset DOIs and licenses.
- [ ] Re-run the complete paper-scale suite from a clean clone before the
      archival release.
- [ ] Upload large licensed artifacts separately and record immutable URLs and
      SHA-256 digests if they are needed for full reproduction.

## Final clean-clone test

    python -m pip install -r requirements-dev.txt
    python -m pip install --no-deps -e .
    python scripts/check_release.py --strict
    python scripts/build_release_manifest.py --check
    python scripts/run_smoke.py --tests-only
    python -m build

The strict release audit must pass before every public tag. Cache, privacy,
third-party boundary, packaging, license, and repository-metadata violations
are release-blocking errors.
