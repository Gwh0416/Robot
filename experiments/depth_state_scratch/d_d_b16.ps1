# D_D Depth + State with ViT-B/16. Only train by default. Use -Stage Infer or All for CALVIN.
# Stage two fine-tunes the whole vision encoder. Keep its batch small on the 12 GiB RTX 3080.
param(
    [ValidateSet('Train','Infer','All')][string]$Stage = 'Train',
    [string]$Python = 'E:\Code\Miniconda\envs\Robot\python.exe',
    [int]$FirstEpochs = 15,
    [int]$SecondEpochs = 15,
    [int]$FirstBatchSize = 32,
    [int]$SecondBatchSize = 4,
    [int]$FirstNumWorkers = 2,
    [int]$SecondNumWorkers = 3,
    [int]$NumWorkers = 8,
    [ValidateSet('best','last')][string]$Checkpoint = 'best',
    [ValidateSet('cache','npz','auto')][string]$DataSource = 'cache',
    [string]$RunDir,
    [switch]$Smoke,
    # Per epoch, update last.pt by percentage, batch count, or 0 for epoch end only.
    [string]$FirstSaveEveryBatches = '50%',
    [string]$SecondSaveEveryBatches = '20%'
)

$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$Options = @('--dataset', 'D_D', '--arm', 'depth_state', '--vision_encoder', 'ViT-B-16')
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
        if ($LASTEXITCODE -ne 0) { throw 'D_D ViT-B/16 training failed. See the error above.' }
    }
    if ($Stage -in 'Infer','All') {
        $env:PYTHONHASHSEED = $PriorHashSeed
        & $Python -B -u -m experiments.depth_state_scratch.evaluate @Options --checkpoint $Checkpoint.ToLowerInvariant() --num_workers $NumWorkers
        if ($LASTEXITCODE -ne 0) { throw 'D_D ViT-B/16 evaluation failed. Rerun to resume.' }
    }
}
finally {
    Pop-Location
    $env:PYTHONHASHSEED = $PriorHashSeed
}
