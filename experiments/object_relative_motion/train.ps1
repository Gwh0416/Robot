param(
    [string]$Python = 'E:\Code\Miniconda\envs\Robot\python.exe',
    [int]$FirstEpochs = 15,
    [int]$SecondEpochs = 15,
    [int]$FirstBatchSize = 32,
    [int]$SecondBatchSize = 16,
    [int]$FirstNumWorkers = 8,
    [int]$SecondNumWorkers = 6,
    [double]$MotionWeight = 0.02,
    [string]$RunDir,
    [switch]$Smoke,
    [ValidateSet('motion','baseline')][string]$Arm = 'motion'
)

$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$RunOptions = @('--arm', $Arm.ToLowerInvariant(), '--first_epochs', $FirstEpochs, '--second_epochs', $SecondEpochs,
    '--first_batch_size', $FirstBatchSize, '--second_batch_size', $SecondBatchSize,
    '--first_num_workers', $FirstNumWorkers, '--second_num_workers', $SecondNumWorkers,
    '--motion_weight', $MotionWeight.ToString([Globalization.CultureInfo]::InvariantCulture))
if ($RunDir) { $RunOptions += @('--run_dir', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunDir)) }
if ($Smoke) { $RunOptions += '--smoke' }
$PriorHashSeed = $env:PYTHONHASHSEED
$env:PYTHONHASHSEED = '416'
Push-Location -LiteralPath $Repo
try {
    & $Python -B -u -m experiments.object_relative_motion.train @RunOptions
    if ($LASTEXITCODE -ne 0) { throw "$Arm training failed with code $LASTEXITCODE. See the error above." }
}
finally {
    Pop-Location
    $env:PYTHONHASHSEED = $PriorHashSeed
}
