$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$condaExe = (Get-Command conda.exe).Source
$seeds = @(8789, 17195, 25601, 34007, 42413)

foreach ($seed in $seeds) {
    $runName = "c1_seed$seed"
    $runDir = Join-Path $projectRoot "baseline_runs\sefa_worldsync\$runName"
    New-Item -ItemType Directory -Force -Path $runDir | Out-Null
    $stdout = Join-Path $runDir "stdout.log"
    $stderr = Join-Path $runDir "stderr.log"
    $arguments = @(
        "run", "--no-capture-output", "-n", "poi",
        "python", "-u", "adapters\run_sefa_experiment.py",
        "--config", "c1",
        "--seed", "$seed",
        "--epochs", "40",
        "--batch-size", "512",
        "--num-samples-train", "16",
        "--num-samples-predict", "32",
        "--num-samples-acquire", "16",
        "--val-limit", "4096",
        "--eval-limit", "256",
        "--max-acquisitions", "12",
        "--eval-batch-size", "32",
        "--output", "baseline_runs\sefa_worldsync\$runName"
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
        throw "SEFA repeat $seed failed with exit code $($process.ExitCode)."
    }
}
