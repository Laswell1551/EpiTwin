$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$seeds = @(8789, 17195, 25601, 34007, 42413)

foreach ($seed in $seeds) {
    $runName = "c9_seed$seed"
    $runDir = Join-Path $projectRoot "baseline_runs\sefa_worldsync\$runName"
    New-Item -ItemType Directory -Force -Path $runDir | Out-Null
    $stdout = Join-Path $runDir "stdout.log"
    $stderr = Join-Path $runDir "stderr.log"
    & conda run --no-capture-output -n poi python -u `
        adapters\run_sefa_experiment.py `
        --config c9 `
        --seed $seed `
        --epochs 40 `
        --batch-size 512 `
        --num-samples-train 16 `
        --num-samples-predict 32 `
        --num-samples-acquire 16 `
        --val-limit 4096 `
        --eval-limit 256 `
        --max-acquisitions 12 `
        --eval-batch-size 32 `
        --output "baseline_runs\sefa_worldsync\$runName" `
        1>> $stdout 2>> $stderr
    if ($LASTEXITCODE -ne 0) {
        throw "SEFA C9 run failed for seed $seed with exit code $LASTEXITCODE"
    }
}
