$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$condaExe = (Get-Command conda.exe).Source
$freshSeeds = @(50819, 59225, 67631, 76037, 84443)
$masterLog = Join-Path $projectRoot "baseline_runs\common_feature_10seed_extension.stdout.log"

function Invoke-LoggedPython {
    param(
        [string[]]$Arguments,
        [string]$RunDirectory
    )
    New-Item -ItemType Directory -Force -Path $RunDirectory | Out-Null
    $stdout = Join-Path $RunDirectory "stdout.log"
    $stderr = Join-Path $RunDirectory "stderr.log"
    $process = Start-Process `
        -FilePath $condaExe `
        -ArgumentList (@("run", "--no-capture-output", "-n", "poi", "python", "-u") + $Arguments) `
        -WorkingDirectory $projectRoot `
        -RedirectStandardOutput $stdout `
        -RedirectStandardError $stderr `
        -PassThru `
        -Wait `
        -WindowStyle Hidden
    if ($process.ExitCode -ne 0) {
        throw "Run failed in $RunDirectory with exit code $($process.ExitCode)."
    }
}

foreach ($seed in $freshSeeds) {
    $runDir = Join-Path $projectRoot "baseline_runs\episync_feature\seed$seed"
    "[$(Get-Date -Format s)] EpiSync-feature seed=$seed" | Add-Content -LiteralPath $masterLog
    Invoke-LoggedPython -RunDirectory $runDir -Arguments @(
        "adapters\run_episync_feature_experiment.py",
        "--seed", "$seed",
        "--eval-limit", "256",
        "--max-acquisitions", "12",
        "--quadrature-points", "24",
        "--output", "baseline_runs\episync_feature\seed$seed"
    )
}

foreach ($config in @("c1", "c9")) {
    foreach ($seed in $freshSeeds) {
        $runDir = Join-Path $projectRoot "baseline_runs\sefa_worldsync\${config}_seed$seed"
        "[$(Get-Date -Format s)] SEFA-$($config.ToUpper()) seed=$seed" | Add-Content -LiteralPath $masterLog
        Invoke-LoggedPython -RunDirectory $runDir -Arguments @(
            "adapters\run_sefa_experiment.py",
            "--config", $config,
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
            "--output", "baseline_runs\sefa_worldsync\${config}_seed$seed"
        )
    }
}

foreach ($seed in $freshSeeds) {
    $runDir = Join-Path $projectRoot "baseline_runs\xai_rank_worldsync\gxi_seed$seed"
    "[$(Get-Date -Format s)] XAI-Rank-GxI seed=$seed" | Add-Content -LiteralPath $masterLog
    Invoke-LoggedPython -RunDirectory $runDir -Arguments @(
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
}

"[$(Get-Date -Format s)] all extension runs complete" | Add-Content -LiteralPath $masterLog

