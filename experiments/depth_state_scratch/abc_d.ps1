# ABC -> D only. Train and Infer can be run separately, or use -Stage All.
# Save intervals accept a batch count, a percentage of each epoch, or 0 for epoch end only.
# Rerun with the same settings to resume. Only completed epochs compete for best.pt.
param(
    [ValidateSet('Train','Infer','All')][string]$Stage = 'Train',
    [string]$Python = 'E:\Code\Miniconda\envs\Robot\python.exe',
    [int]$FirstEpochs = 15,
    [int]$SecondEpochs = 15,
    [int]$FirstBatchSize = 64,
    [int]$SecondBatchSize = 16,
    [int]$FirstNumWorkers = 8,
    [int]$SecondNumWorkers = 3,
    [int]$NumWorkers = 8,
    [ValidateSet('best','last')][string]$Checkpoint = 'best',
    [string]$RunDir,
    [switch]$Smoke,
    [ValidateSet('cache','npz')][string]$DataSource = 'cache',
    [string]$FirstSaveEveryBatches = '50%',
    [string]$SecondSaveEveryBatches = '25%'
)

$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$Options = @('--dataset', 'ABC_D', '--arm', 'depth_state')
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
        if ($LASTEXITCODE -ne 0) { throw 'ABC_D training failed. Rerun to resume.' }
    }
    if ($Stage -in 'Infer','All') {
        $env:PYTHONHASHSEED = $PriorHashSeed
        & $Python -B -u -m experiments.depth_state_scratch.evaluate @Options --checkpoint $Checkpoint.ToLowerInvariant() --num_workers $NumWorkers
        if ($LASTEXITCODE -ne 0) { throw 'ABC_D evaluation failed. See the error above.' }
    }
}
finally {
    Pop-Location
    $env:PYTHONHASHSEED = $PriorHashSeed
}
