$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

& (Join-Path $PSScriptRoot "run_sefa_repeats.ps1")
& python adapters\analyze_sefa_repeats.py --config c1
if ($LASTEXITCODE -ne 0) {
    throw "Corrected C1 aggregation failed."
}

& (Join-Path $PSScriptRoot "run_c9_repeats.ps1")
& python adapters\analyze_sefa_repeats.py --config c9
if ($LASTEXITCODE -ne 0) {
    throw "C9 aggregation failed."
}
