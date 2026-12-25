param(
    [string]$Python = 'E:\Code\Miniconda\envs\Robot\python.exe',
    [int]$FirstEpochs = 15,
    [int]$SecondEpochs = 15,
    [int]$FirstBatchSize = 32,
    [int]$SecondBatchSize = 16,
    [int]$FirstNumWorkers = 8,
    [int]$SecondNumWorkers = 3,
    [string]$RunDir,
    [switch]$Smoke
)

$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$RunOptions = @('--first_epochs', $FirstEpochs, '--second_epochs', $SecondEpochs,
    '--first_batch_size', $FirstBatchSize, '--second_batch_size', $SecondBatchSize,
    '--first_num_workers', $FirstNumWorkers, '--second_num_workers', $SecondNumWorkers)
if ($RunDir) { $RunOptions += @('--run_dir', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunDir)) }
if ($Smoke) { $RunOptions += '--smoke' }
$PriorHashSeed = $env:PYTHONHASHSEED
$env:PYTHONHASHSEED = '416'
Push-Location -LiteralPath $Repo
try {
    & $Python -B -m experiments.contact_flow.train @RunOptions
    if ($LASTEXITCODE -ne 0) { throw 'Contact Flow training failed. Rerun to resume.' }
}
finally {
    Pop-Location
    $env:PYTHONHASHSEED = $PriorHashSeed
}
