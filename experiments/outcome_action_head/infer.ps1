param(
    [string]$Python = 'E:\Code\Miniconda\envs\Robot\python.exe',
    [int]$NumWorkers = 8,
    [string]$RunDir,
    [ValidateSet('best','last')][string]$Checkpoint = 'best',
    [ValidateSet('weighted','uniform')][string]$Mode = 'weighted',
    [switch]$Smoke
)

$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$RunOptions = @('--mode', $Mode, '--checkpoint', $Checkpoint, '--num_workers', $NumWorkers)
if ($RunDir) { $RunOptions += @('--run_dir', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunDir)) }
if ($Smoke) { $RunOptions += '--smoke' }
Push-Location -LiteralPath $Repo
try {
    & $Python -B -m experiments.outcome_action_head.evaluate @RunOptions
    if ($LASTEXITCODE -ne 0) { throw "Outcome action-head evaluation exited with code $LASTEXITCODE. See the message above." }
}
finally {
    Pop-Location
}
