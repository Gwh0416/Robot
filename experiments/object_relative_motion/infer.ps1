param(
    [string]$Python = 'E:\Code\Miniconda\envs\Robot\python.exe',
    [int]$NumWorkers = 8,
    [ValidateSet('best','last')][string]$Checkpoint = 'best',
    [string]$RunDir,
    [switch]$Smoke,
    [ValidateSet('motion','baseline')][string]$Arm = 'motion'
)

$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$RunOptions = @('--arm', $Arm.ToLowerInvariant(), '--num_workers', $NumWorkers, '--checkpoint', $Checkpoint.ToLowerInvariant())
if ($RunDir) { $RunOptions += @('--run_dir', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunDir)) }
if ($Smoke) { $RunOptions += '--smoke' }
Push-Location -LiteralPath $Repo
try {
    & $Python -B -u -m experiments.object_relative_motion.evaluate @RunOptions
    if ($LASTEXITCODE -ne 0) { throw "$Arm evaluation failed with code $LASTEXITCODE. See the error above." }
}
finally {
    Pop-Location
}
