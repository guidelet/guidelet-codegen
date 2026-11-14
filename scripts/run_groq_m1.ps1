# Run only AFTER the B16 PR has been merged. Windows PowerShell 5.1.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$EnvFile,
    [Parameter(Mandatory = $true)][string]$SnapshotDir,
    [Parameter(Mandatory = $true)][string]$RunDir,
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$configPath = (Resolve-Path -LiteralPath $EnvFile).Path
$snapshotPath = (Resolve-Path -LiteralPath $SnapshotDir).Path
$selection = Get-Content -LiteralPath (Join-Path $snapshotPath 'selection.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if (@($selection.selection).Count -ne 40) {
    throw 'Expected the entire 40-problem eval-codegen-v1 selection.'
}
$runPath = [System.IO.Path]::GetFullPath($RunDir)
if ((Test-Path -LiteralPath $runPath) -and -not $Resume) {
    throw 'RunDir already exists; use a new directory or explicitly pass -Resume.'
}
if ($Resume -and -not (Test-Path -LiteralPath (Join-Path $runPath 'manifest.json'))) {
    throw 'Resume requires the original run manifest.'
}
New-Item -ItemType Directory -Path $runPath -Force | Out-Null
$log = Join-Path $runPath ('console-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
$pilotArgs = @(
    'scripts/pilot_codegen.py', '--env-file', $configPath,
    '--problem-source', 'eval-snapshot', '--eval-snapshot-dir', $snapshotPath,
    '--eval-snapshot-revision', 'c68defd4', '--problems', '40',
    '--language', 'cpp17', '--approaches', '3', '--temperature', '0.2', '--seed', '42',
    '--reasoning-effort', 'low', '--max-output-tokens', '2048',
    '--steps', 'P1,P2,P3,P5,P6', '--run-dir', $runPath
)
if ($Resume) { $pilotArgs += @('--resume-p2', '--retry-failed') }
$started = Get-Date
('started_at=' + $started.ToString('o')) | Tee-Object -FilePath $log
$runExit = 2
Push-Location -LiteralPath $repo
try {
    # Native stderr must be logged without PS 5.1 converting it into a terminating error.
    $ErrorActionPreference = 'Continue'
    & uv run --no-sync python -u @pilotArgs 2>&1 | Tee-Object -FilePath $log -Append
    $runExit = $LASTEXITCODE
    if ($null -eq $runExit) { $runExit = 2 }
}
finally {
    $ErrorActionPreference = 'Stop'
    Pop-Location
    ('finished_at=' + (Get-Date).ToString('o')) | Tee-Object -FilePath $log -Append
    ('elapsed_seconds=' + ((Get-Date) - $started).TotalSeconds) | Tee-Object -FilePath $log -Append
    ('exit_code=' + $runExit) | Tee-Object -FilePath $log -Append
}
exit $runExit
