# Third-party components

The public EpiTwin repository contains first-party source, adapters, tests, and
small release artifacts only. It does not vendor any third-party repository,
nested `.git` directory, `.env` file, external dataset, model weight, or build
tree.

The canonical provenance records are:

- `third_party/registry.yaml`: readable source, revision, license evidence,
  non-vendoring decision, and patch mapping;
- `third_party/revisions.lock`: compact immutable checkout coordinates; and
- `third_party/patches/`: first-party compatibility changes only.

## Audited upstream inputs

| ID | Upstream | Locked revision | License observed at that revision | Vendored |
| --- | --- | --- | --- | --- |
| `aaco` | [lupalab/aaco](https://github.com/lupalab/aaco.git) | `3b2316661651699d11e904e9c5911c175e8b2fdc` | `NOASSERTION` | No |
| `activeDT` | [MatteoTorzy/activeDT](https://github.com/MatteoTorzy/activeDT.git) | `2da9bee8f76fa6740c04379a3ef0b84b9ba452d0` | MIT | No |
| `age-aware-remote-mdp` | [AiminLi-Hi/Age-Aware-Remote-MDP](https://github.com/AiminLi-Hi/Age-Aware-Remote-MDP.git) | `5ac287edfd7c755948fcae7f4b7cf45cb6460d3d` | MIT | No |
| `costrl` | [leao1995/CostRL](https://github.com/leao1995/CostRL.git) | `1ccbebf50660d4b5167b22b962c8729907bcfe64` | `NOASSERTION` | No |
| `multiagent-active-inference` | [FrancescoMaria28/Active_Inference_pymdp](https://github.com/FrancescoMaria28/Active_Inference_pymdp.git) | `ef3719a607fa0c6726a13fe9093c2843d22d7c3b` | `NOASSERTION` | No |
| `oran-sc-ric` | [srsran/oran-sc-ric](https://github.com/srsran/oran-sc-ric.git) | `621ade26251f69a4ad079ba98bb708d8e5aeeb98` | Mixed; see upstream `LICENSE` and `COPYRIGHT` | No |
| `sefa` | [a-norcliffe/SEFA](https://github.com/a-norcliffe/SEFA.git) | `3af8da2c9212c294fc7fedad27bc31045db7607a` | MIT | No |
| `xai-rank` | [vkola-lab/icml2025](https://github.com/vkola-lab/icml2025.git) | `d08f39ae7a50c0dd2bc6d9113d9a124b1cec085e` | MIT | No |

`NOASSERTION` means that the audited checkout contained no LICENSE, LICENCE,
COPYING, NOTICE, or explicit README/package license declaration. It must not be
read as permission to copy or redistribute the upstream code. EpiTwin therefore
records those revisions for provenance without packaging their contents.

The O-RAN checkout is not accurately described by a single SPDX identifier.
Its top-level `LICENSE` contains GNU AGPL version 3, while its `COPYRIGHT`
manifest identifies specific Apache-2.0 and O-RAN Adopter-licensed files. Users
must review both upstream documents before constructing that optional stack.

## Compatibility patches

Two optional patch records are distributed without upstream source:

- `third_party/patches/SEFA-pytorch-reshape.patch` preserves the existing
  mechanical PyTorch compatibility note for the locked SEFA revision.
- `third_party/patches/oran-sc-ric-epitwin-compat.patch` is a Git-format patch
  containing only the two EpiTwin interoperability changes: configurable
  PLMN/SST/SD parameters for RC Style-2 Action-6 and optional RIC Control
  ACK/FAILURE callbacks.

Patches do not relicense upstream files. Obtain the upstream checkout
independently, review its terms, verify its revision, and apply only the patch
listed for that component.

## Adapter and evidence boundary

The adapter directory contains first-party interfaces for the common WorldSync
task. An adapter result is not automatically a native reproduction of the
upstream method. Manifests must continue to distinguish official, native,
adapted, and proxy evidence and record any environment or assumption change.

External datasets, raw PCAPs, and network logs are governed separately by
`docs/DATA.md`. No software license in this repository changes their terms.
