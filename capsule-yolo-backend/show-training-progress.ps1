param(
    [Parameter(Mandatory = $true)]
    [string]$RunId
)

$ErrorActionPreference = "Continue"
$projectDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
$statusPath = Join-Path $projectDirectory "training\status.json"
$host.UI.RawUI.WindowTitle = "Capsule YOLO training - $RunId"

Push-Location $projectDirectory
try {
    while ($true) {
        $status = $null
        if (Test-Path -LiteralPath $statusPath) {
            try {
                $status = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
            }
            catch {
                $status = $null
            }
        }

        Clear-Host
        Write-Host "Capsule YOLO11s-OBB training" -ForegroundColor Cyan
        Write-Host "Run: $RunId"
        if ($null -ne $status -and [string]$status.run_id -eq $RunId) {
            Write-Host "Status: $($status.status)" -ForegroundColor Yellow
            Write-Host "Started: $($status.started_at)"
            if ($status.tasks) { Write-Host "Tasks: $($status.tasks)  Regions: $($status.regions)" }
        }
        Write-Host ""
        Write-Host "Recent backend output:" -ForegroundColor Cyan
        & docker compose logs --no-color --tail 80 capsule-yolo-backend 2>&1

        if ($null -ne $status -and [string]$status.run_id -eq $RunId -and $status.status -in @("completed", "failed")) {
            Write-Host ""
            if ($status.status -eq "completed") {
                Write-Host "Training completed: $($status.model_version)" -ForegroundColor Green
                Write-Host "Checkpoint: $($status.checkpoint)"
            }
            else {
                Write-Host "Training failed: $($status.error)" -ForegroundColor Red
            }
            break
        }
        Start-Sleep -Seconds 2
    }
}
finally {
    Pop-Location
}

Write-Host ""
Read-Host "Press Enter to close this window"
