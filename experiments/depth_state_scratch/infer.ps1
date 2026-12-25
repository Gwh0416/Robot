param(
    [string]$Python = 'E:\Code\Miniconda\envs\Robot\python.exe',
    [ValidateSet('historical','both','baseline','depth_state')][string]$Arm = 'historical',
    [int]$NumWorkers = 8,
    [string]$RunDir,
    [switch]$Smoke,
    [ValidateSet('best','last')][string]$Checkpoint = 'best'
)

$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$RunOptions = @('--arm', $Arm, '--checkpoint', $Checkpoint, '--num_workers', $NumWorkers)
if ($RunDir) { $RunOptions += @('--run_dir', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunDir)) }
if ($Smoke) { $RunOptions += '--smoke' }
Push-Location -LiteralPath $Repo
try {
    & $Python -B -m experiments.depth_state_scratch.evaluate @RunOptions
    if ($LASTEXITCODE -ne 0) { throw "CALVIN evaluation exited with code $LASTEXITCODE. See the message above." }
}
finally {
    Pop-Location
}
