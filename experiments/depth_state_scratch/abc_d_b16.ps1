# ABC -> D, Depth + State, ViT-B/16. Default to training on the prepared ABC_D cache.
param(
    [ValidateSet('Train','Infer','All')][string]$Stage = 'Train',
    [string]$Python = 'python',
    [int]$FirstEpochs = 15,
    [int]$SecondEpochs = 15,
    [int]$FirstBatchSize = 32,
    [int]$SecondBatchSize = 4,
    [int]$FirstNumWorkers = 2,
    [int]$SecondNumWorkers = 3,
    [int]$NumWorkers = 8,
    [ValidateSet('best','last')][string]$Checkpoint = 'best',
    [ValidateSet('cache','npz')][string]$DataSource = 'cache',
    [string]$RunDir,
    [switch]$Smoke,
    # Within each epoch, update last.pt by percentage, batch count, or 0 for epoch end only.
    [string]$FirstSaveEveryBatches = '50%',
    [string]$SecondSaveEveryBatches = '25%'
)

$ErrorActionPreference = 'Stop'
# Prefer the activated environment. Also support launching from Miniconda base.
if (-not $PSBoundParameters.ContainsKey('Python') -and $env:CONDA_PREFIX) {
    $Interpreter = if ($env:CONDA_DEFAULT_ENV -eq 'base') { 'envs\Robot\python.exe' } else { 'python.exe' }
    $Candidate = Join-Path $env:CONDA_PREFIX $Interpreter
    if (Test-Path -LiteralPath $Candidate -PathType Leaf) { $Python = $Candidate }
}

$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$Options = @('--dataset', 'ABC_D', '--arm', 'depth_state', '--vision_encoder', 'ViT-B-16')
if ($RunDir) { $Options += @('--run_dir', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunDir)) }
if ($Smoke) { $Options += '--smoke' }
$PriorHashSeed = $env:PYTHONHASHSEED
Push-Location -LiteralPath $Repo
try {
    if ($Stage -in 'Train','All') {
        $env:PYTHONHASHSEED = '416'
        $Training = @('--data_source', $DataSource.ToLowerInvariant(),
            '--first_epochs', $FirstEpochs, '--second_epochs', $SecondEpochs,
            '--first_batch_size', $FirstBatchSize, '--second_batch_size', $SecondBatchSize,
            '--first_num_workers', $FirstNumWorkers, '--second_num_workers', $SecondNumWorkers,
            '--first_save_every_batches', $FirstSaveEveryBatches,
            '--second_save_every_batches', $SecondSaveEveryBatches)
        & $Python -B -u -m experiments.depth_state_scratch.train @Options @Training
        if ($LASTEXITCODE -ne 0) { throw 'ABC_D ViT-B/16 training failed. Rerun to resume.' }
    }
    if ($Stage -in 'Infer','All') {
        $env:PYTHONHASHSEED = $PriorHashSeed
        & $Python -B -u -m experiments.depth_state_scratch.evaluate @Options --checkpoint $Checkpoint.ToLowerInvariant() --num_workers $NumWorkers
        if ($LASTEXITCODE -ne 0) { throw 'ABC_D ViT-B/16 evaluation failed. Rerun to resume.' }
    }
}
finally {
    Pop-Location
    $env:PYTHONHASHSEED = $PriorHashSeed
}
