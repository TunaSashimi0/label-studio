[CmdletBinding()]
param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$projectRoot = $PSScriptRoot
$labelStudioExecutable = Join-Path $projectRoot ".venv\Scripts\label-studio.exe"
$documentRoot = Join-Path $projectRoot "data"
$localStoragePath = Join-Path $documentRoot "local-files"

if (-not (Test-Path -LiteralPath $labelStudioExecutable -PathType Leaf)) {
    throw "Label Studio is not installed in '$projectRoot\.venv'."
}

New-Item -ItemType Directory -Path $localStoragePath -Force | Out-Null

# The host environment defines DEBUG=release, which Label Studio does not accept.
$env:DEBUG = "false"
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = "true"
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = $documentRoot

Write-Host "Local files document root: $documentRoot"
Write-Host "Local storage path for the Label Studio UI: $localStoragePath"

$labelStudioArguments = @("start")
if ($NoBrowser) {
    $labelStudioArguments = @("--no-browser") + $labelStudioArguments
}

& $labelStudioExecutable @labelStudioArguments
exit $LASTEXITCODE
