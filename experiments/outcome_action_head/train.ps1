param(
    [string]$Python = 'E:\Code\Miniconda\envs\Robot\python.exe',
    [ValidateSet('weighted', 'uniform')]
    [string]$Mode = 'weighted',
    [int]$Epochs = 10,
    [int]$StateBatchSize = 4,
    [int]$DemoBatchSize = 8,
    [int]$NumWorkers = 2,
    [double]$LearningRate = 1e-5,
    [double]$DemoWeight = 1,
    [double]$OutcomeWeight = 1,
    [string]$RunDir,
    [switch]$Smoke
)

$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$Options = @('--mode', $Mode, '--epochs', $Epochs, '--state_batch_size', $StateBatchSize,
    '--demo_batch_size', $DemoBatchSize, '--num_workers', $NumWorkers,
    '--learning_rate', $LearningRate.ToString([Globalization.CultureInfo]::InvariantCulture),
    '--demo_weight', $DemoWeight.ToString([Globalization.CultureInfo]::InvariantCulture),
    '--outcome_weight', $OutcomeWeight.ToString([Globalization.CultureInfo]::InvariantCulture))
if ($RunDir) { $Options += @('--run_dir', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunDir)) }
if ($Smoke) { $Options += '--smoke' }
$PriorHashSeed = $env:PYTHONHASHSEED
$env:PYTHONHASHSEED = '416'
Push-Location -LiteralPath $Repo
try {
    & $Python -B -m experiments.outcome_action_head.train @Options
    if ($LASTEXITCODE -ne 0) { throw 'Action-head training failed. Check the error above. Rerun to resume.' }
}
finally {
    Pop-Location
    $env:PYTHONHASHSEED = $PriorHashSeed
}
