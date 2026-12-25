param(
    [string]$Python = 'E:\Code\Miniconda\envs\Robot\python.exe',
    [string]$RunDir,
    [int]$NumWorkers = 6,
    [switch]$Smoke,
    [switch]$PlanOnly,
    [switch]$CheckResume,
    [switch]$NoCudaGraph,
    [switch]$Original
)

$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$RunOptions = @('--num_workers', $NumWorkers)
if ($RunDir) {
    $RunOptions += @('--run_dir', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunDir))
}
if ($Smoke) { $RunOptions += '--smoke' }
if ($PlanOnly) { $RunOptions += '--plan_only' }
if ($CheckResume) { $RunOptions += '--check_resume' }
if ($NoCudaGraph) { $RunOptions += '--no_cuda_graph' }
if ($Original) { $RunOptions += '--original' }

$PriorHashSeed = $env:PYTHONHASHSEED
$env:PYTHONHASHSEED = '416'
Push-Location -LiteralPath $Repo
try {
    & $Python -B -m experiments.outcome_action_head.collect @RunOptions
    if ($LASTEXITCODE -ne 0) { throw 'Action outcome collection failed. Rerun with the same settings to resume.' }
}
finally {
    Pop-Location
    $env:PYTHONHASHSEED = $PriorHashSeed
}
