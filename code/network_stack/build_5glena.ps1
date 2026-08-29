param(
    [Parameter(Mandatory = $true)]
    [string]$Ns3Root,
    [string]$ToolchainBin = $env:EPITWIN_TOOLCHAIN_BIN,
    [string]$Python = $env:EPITWIN_NS3_PYTHON,
    [string]$ArtifactDir = ''
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Source = Join-Path $PSScriptRoot 'episync-nr-closed-loop.cc'
$Scratch = Join-Path $Ns3Root 'scratch\episync-nr-closed-loop.cc'
if (-not $ArtifactDir) {
    $ArtifactDir = Join-Path $ProjectRoot 'results\generated\5glena_closed_loop\build'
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
$Cmake = (Get-Command cmake -ErrorAction Stop).Source
$Compiler = (Get-Command g++ -ErrorAction Stop).Source

New-Item -ItemType Directory -Force -Path $ArtifactDir | Out-Null
Copy-Item -LiteralPath $Source -Destination $Scratch -Force
& $Cmake -E touch $Scratch

Push-Location $Ns3Root
try {
    & $Python .\ns3 configure -d optimized -G Ninja --enable-examples --filter-module-examples-and-tests=nr 2>&1 |
        Tee-Object -FilePath (Join-Path $ArtifactDir 'configure.log')
    if ($LASTEXITCODE -ne 0) { throw "ns-3 configure failed with exit code $LASTEXITCODE" }

    & $Python .\ns3 build cttc-nr-demo 2>&1 |
        Tee-Object -FilePath (Join-Path $ArtifactDir 'build_official_demo.log')
    if ($LASTEXITCODE -ne 0) { throw "Official cttc-nr-demo build failed with exit code $LASTEXITCODE" }

    & $Python .\ns3 build episync-nr-closed-loop 2>&1 |
        Tee-Object -FilePath (Join-Path $ArtifactDir 'build.log')
    if ($LASTEXITCODE -ne 0) { throw "5G-LENA experiment build failed with exit code $LASTEXITCODE" }

    $ns3Commit = (& git rev-parse HEAD).Trim()
    $nrCommit = (& git -C .\contrib\nr rev-parse HEAD).Trim()
    @"
ns3_version=3.48
ns3_commit=$ns3Commit
nr_version=5.0
nr_commit=$nrCommit
compiler=$(& $Compiler --version | Select-Object -First 1)
cmake=$(& $Cmake --version | Select-Object -First 1)
"@ | Set-Content -LiteralPath (Join-Path $ArtifactDir 'toolchain_manifest.txt') -Encoding utf8
}
finally {
    Pop-Location
}
