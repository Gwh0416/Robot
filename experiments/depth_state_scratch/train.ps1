param(
    [string]$Python = 'E:\Code\Miniconda\envs\Robot\python.exe',
    [ValidateSet('both','baseline','depth_state')][string]$Arm = 'depth_state',
    [int]$FirstEpochs = 15,
    [int]$SecondEpochs = 15,
    [int]$FirstBatchSize = 32,
    [int]$SecondBatchSize = 16,
    [int]$NumWorkers,
    [string]$RunDir,
    [switch]$Smoke,
    [int]$FirstNumWorkers = 8,
    [int]$SecondNumWorkers = 6,
    [ValidateSet('auto','cache','npz')][string]$DataSource = 'auto'
)

$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
# Preserve the earlier single override for callers that explicitly pass it.
if ($PSBoundParameters.ContainsKey('NumWorkers')) {
    if (-not $PSBoundParameters.ContainsKey('FirstNumWorkers')) { $FirstNumWorkers = $NumWorkers }
    if (-not $PSBoundParameters.ContainsKey('SecondNumWorkers')) { $SecondNumWorkers = $NumWorkers }
}
$RunOptions = @('--data_source', $DataSource.ToLowerInvariant(),
    '--first_epochs', $FirstEpochs, '--second_epochs', $SecondEpochs,
    '--first_batch_size', $FirstBatchSize, '--second_batch_size', $SecondBatchSize,
    '--first_num_workers', $FirstNumWorkers, '--second_num_workers', $SecondNumWorkers)
if ($RunDir) { $RunOptions += @('--run_dir', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunDir)) }
if ($Smoke) { $RunOptions += '--smoke' }
$Arms = if ($Arm -eq 'both') { @('baseline','depth_state') } else { @($Arm) }
$PriorHashSeed = $env:PYTHONHASHSEED
$env:PYTHONHASHSEED = '416'
Push-Location -LiteralPath $Repo
try {
    foreach ($Name in $Arms) {
        & $Python -B -u -m experiments.depth_state_scratch.train --arm $Name.ToLowerInvariant() @RunOptions
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $Name. Rerun to resume." }
    }
}
finally {
    Pop-Location
    $env:PYTHONHASHSEED = $PriorHashSeed
}
