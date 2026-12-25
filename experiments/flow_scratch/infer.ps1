param(
    [string]$Python = 'E:\Code\Miniconda\envs\Robot\python.exe',
    [int]$NumWorkers = 8,
    [string]$RunDir,
    [switch]$Smoke,
    [ValidateSet('best','last')][string]$Checkpoint = 'last'
)

$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$RunOptions = @('--checkpoint', $Checkpoint, '--num_workers', $NumWorkers)
if ($RunDir) { $RunOptions += @('--run_dir', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunDir)) }
if ($Smoke) { $RunOptions += '--smoke' }
Push-Location -LiteralPath $Repo
try {
    & $Python -B -m experiments.flow_scratch.evaluate @RunOptions
    if ($LASTEXITCODE -ne 0) { throw "Flow assessment exited with code $LASTEXITCODE. See the message above." }
}
finally {
    Pop-Location
}
