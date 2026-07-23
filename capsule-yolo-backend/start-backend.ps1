param(
    [switch]$Build
)

$ErrorActionPreference = "Stop"
$projectDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
$watcherScript = Join-Path $projectDirectory "watch-training.ps1"

$watcherArguments = @(
    "-NoLogo",
    "-ExecutionPolicy", "Bypass",
    "-File", ('"{0}"' -f $watcherScript)
)
Start-Process `
    -FilePath "powershell.exe" `
    -ArgumentList $watcherArguments `
    -WindowStyle Hidden

Push-Location $projectDirectory
try {
    if ($Build) {
        docker compose up -d --build
    }
    else {
        docker compose up -d
    }
    if ($LASTEXITCODE -ne 0) {
        throw "docker compose up failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

Write-Host "Capsule YOLO backend is running."
Write-Host "A training progress window will open when Label Studio starts training."
