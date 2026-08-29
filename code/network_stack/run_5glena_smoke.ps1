param(
    [Parameter(Mandatory = $true)]
    [string]$Ns3Root,
    [string]$ToolchainBin = $env:EPITWIN_TOOLCHAIN_BIN,
    [string]$Python = $env:EPITWIN_NS3_PYTHON,
    [string]$RunDir = ''
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $RunDir) {
    $RunDir = Join-Path $ProjectRoot 'results\generated\5glena_closed_loop\smoke'
}
if (-not (Test-Path -LiteralPath $Ns3Root -PathType Container)) {
    throw "ns-3 root does not exist: $Ns3Root"
}
if ($ToolchainBin) {
    $env:PATH = "$ToolchainBin;$env:PATH"
}
if (-not $Python) {
    $Python = (Get-Command python -ErrorAction Stop).Source
}
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python executable does not exist: $Python"
}

New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
Push-Location $Ns3Root
try {
    $officialRun = 'cttc-nr-demo --doubleOperationalBand=false --ueNumPergNb=2 --simTime=600ms --lambdaUll=100 --simTag=cttc_nr_demo.txt --outputDir="{0}"' -f $RunDir
    & $Python .\ns3 run $officialRun 2>&1 |
        Tee-Object -FilePath (Join-Path $RunDir 'official_cttc_nr_demo.log')
    if ($LASTEXITCODE -ne 0) { throw "Official 5G-LENA demo failed with exit code $LASTEXITCODE" }
    if (-not (Test-Path -LiteralPath (Join-Path $RunDir 'cttc_nr_demo.txt'))) {
        throw 'Official cttc-nr-demo result was not produced.'
    }

    $summary = Join-Path $RunDir 'episync_nominal_seed10101.csv'
    $epochs = Join-Path $RunDir 'episync_nominal_seed10101_epochs.csv'
    $run = 'episync-nr-closed-loop --method=episync --workload=nominal --seed=10101 --ueCount=4 --queryBudget=2 --grantBudget=2 --simSeconds=0.8 --summaryCsv="{0}" --epochCsv="{1}"' -f $summary, $epochs
    & $Python .\ns3 run $run 2>&1 |
        Tee-Object -FilePath (Join-Path $RunDir 'smoke.log')
    if ($LASTEXITCODE -ne 0) { throw "5G-LENA smoke test failed with exit code $LASTEXITCODE" }
    if (-not (Test-Path -LiteralPath $summary)) {
        throw 'Smoke summary CSV was not produced.'
    }
    Import-Csv -LiteralPath $summary | Format-List
}
finally {
    Pop-Location
}
