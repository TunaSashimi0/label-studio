param()

$ErrorActionPreference = "Stop"
$projectDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
$statusPath = Join-Path $projectDirectory "training\status.json"
$progressScript = Join-Path $projectDirectory "show-training-progress.ps1"

$createdNew = $false
$mutex = [System.Threading.Mutex]::new(
    $true,
    "Global\CapsuleYOLOTrainingMonitor",
    [ref]$createdNew
)
if (-not $createdNew) {
    exit 0
}

function Read-TrainingStatus {
    if (-not (Test-Path -LiteralPath $statusPath)) {
        return $null
    }
    try {
        return Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
    }
    catch {
        # The backend replaces this file atomically, but tolerate a transient read issue.
        return $null
    }
}

try {
    $lastRunId = $null
    $initialStatus = Read-TrainingStatus
    if ($null -ne $initialStatus -and $initialStatus.status -ne "running") {
        $lastRunId = [string]$initialStatus.run_id
    }

    while ($true) {
        $status = Read-TrainingStatus
        if ($null -ne $status) {
            $runId = [string]$status.run_id
            if ($runId -and $runId -ne $lastRunId) {
                $arguments = @(
                    "-NoLogo",
                    "-ExecutionPolicy", "Bypass",
                    "-File", ('"{0}"' -f $progressScript),
                    "-RunId", ('"{0}"' -f $runId)
                )
                Start-Process -FilePath "powershell.exe" -ArgumentList $arguments
                $lastRunId = $runId
            }
        }
        Start-Sleep -Seconds 1
    }
}
finally {
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}
