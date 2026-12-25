param(
    [string]$Python = 'E:\Code\Miniconda\envs\Robot\python.exe',
    [int]$PerTask = 48,
    [int]$NativePerTask = 16,
    [int]$CollectionWorkers = 6,
    [int]$NativeWorkers = 8,
    [int]$Epochs = 35
)

$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..')).Path
Push-Location -LiteralPath $Repo
try {
    Write-Host '[1/3] Collecting recovery data'
    & $Python -B -m experiments.grasp_recovery.learned.collect --per_task $PerTask --num_workers $CollectionWorkers
    if ($LASTEXITCODE -ne 0) { throw 'Recovery data collection failed.' }

    Write-Host '[2/3] Checking fixed-12 continuation'
    & $Python -B -m experiments.grasp_recovery.learned.native_checks --per_task $NativePerTask --num_workers $NativeWorkers
    if ($LASTEXITCODE -ne 0) { throw 'Fixed-12 continuation checks failed.' }

    Write-Host '[3/3] Training the correction model'
    & $Python -B -m experiments.grasp_recovery.learned.train --epochs $Epochs
    if ($LASTEXITCODE -ne 0) { throw 'Recovery training failed.' }
    $Checkpoint = Join-Path $Repo 'experiments\grasp_recovery\runs\learned_model\best.pt'
    if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
        throw "Training did not create $Checkpoint"
    }
    Write-Host "[ready] $Checkpoint"
}
finally {
    Pop-Location
}
