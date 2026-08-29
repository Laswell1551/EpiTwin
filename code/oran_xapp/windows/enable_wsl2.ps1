$ErrorActionPreference = "Stop"

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "This script must run in an elevated PowerShell process."
}

$features = @(
    "Microsoft-Windows-Subsystem-Linux",
    "VirtualMachinePlatform"
)

foreach ($feature in $features) {
    Write-Host "Enabling $feature without an automatic restart..."
    & dism.exe /online /enable-feature "/featurename:$feature" /all /norestart
    if ($LASTEXITCODE -notin @(0, 3010)) {
        throw "DISM failed for $feature with exit code $LASTEXITCODE"
    }
}

Write-Host "WSL2 Windows features are enabled. A restart may be required."
