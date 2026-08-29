$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$seeds = @(8789, 17195, 25601, 34007, 42413, 50819, 59225, 67631, 76037, 84443)

foreach ($seed in $seeds) {
    $output = Join-Path $projectRoot "baseline_runs\aaco_worldsync\aaco_seed$seed"
    New-Item -ItemType Directory -Force -Path $output | Out-Null
    $stdout = Join-Path $output 'stdout.log'
    $stderr = Join-Path $output 'stderr.log'
    Write-Host "Running AACO WorldSync seed $seed"
    & python (Join-Path $projectRoot 'adapters\run_aaco_worldsync_experiment.py') `
        --seed $seed `
        --predictor "baseline_runs/xai_rank_worldsync/gxi_seed$seed/predictor.pt" `
        --output "baseline_runs/aaco_worldsync/aaco_seed$seed" `
        1> $stdout 2> $stderr
    if ($LASTEXITCODE -ne 0) {
        throw "AACO seed $seed failed; inspect $stderr"
    }
}

Write-Host 'All AACO repeats completed.'
