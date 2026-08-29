$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$seeds = @(8789, 17195, 25601, 34007, 42413)

foreach ($seed in $seeds) {
    $runName = "seed$seed"
    $runDir = Join-Path $projectRoot "baseline_runs\episync_feature\$runName"
    New-Item -ItemType Directory -Force -Path $runDir | Out-Null
    $stdout = Join-Path $runDir "stdout.log"
    $stderr = Join-Path $runDir "stderr.log"
    & conda run --no-capture-output -n poi python -u `
        adapters\run_episync_feature_experiment.py `
        --seed $seed `
        --eval-limit 256 `
        --max-acquisitions 12 `
        --quadrature-points 24 `
        --output "baseline_runs\episync_feature\$runName" `
        1>> $stdout 2>> $stderr
    if ($LASTEXITCODE -ne 0) {
        throw "EpiSync feature run failed for seed $seed with exit code $LASTEXITCODE"
    }
}
