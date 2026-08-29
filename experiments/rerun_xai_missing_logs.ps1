$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$condaExe = (Get-Command conda.exe).Source
$seeds = @(8789, 17195, 25601, 34007, 42413)

foreach ($seed in $seeds) {
    $runDir = Join-Path $projectRoot "baseline_runs\xai_rank_worldsync\gxi_seed$seed"
    $stdout = Join-Path $runDir "stdout.log"
    $stderr = Join-Path $runDir "stderr.log"
    $arguments = @(
        "run", "--no-capture-output", "-n", "poi", "python", "-u",
        "adapters\run_xairank_gxi_experiment.py",
        "--seed", "$seed",
        "--device", "cuda",
        "--eval-limit", "256",
        "--max-acquisitions", "12",
        "--predictor-epochs", "12",
        "--policy-epochs", "6",
        "--batch-size", "512",
        "--policy-batch-size", "512",
        "--learning-rate", "8e-4",
        "--policy-learning-rate", "4e-4",
        "--weight-decay", "1e-4",
        "--patience", "4",
        "--val-limit", "12000",
        "--output", "baseline_runs\xai_rank_worldsync\gxi_seed$seed"
    )
    $process = Start-Process `
        -FilePath $condaExe `
        -ArgumentList $arguments `
        -WorkingDirectory $projectRoot `
        -RedirectStandardOutput $stdout `
        -RedirectStandardError $stderr `
        -PassThru `
        -Wait `
        -WindowStyle Hidden
    if ($process.ExitCode -ne 0) {
        throw "XAI log-repair rerun failed for seed $seed with exit code $($process.ExitCode)"
    }
}

