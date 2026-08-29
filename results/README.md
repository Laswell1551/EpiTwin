# Results directory

- reference/: immutable, small machine-readable artifacts retained for audit.
- generated/: local outputs from new runs; ignored by Git.

Never write a new experiment into reference. Compare regenerated files against
reference using manifests and primary-key joins, not row order or values read
from plots.
