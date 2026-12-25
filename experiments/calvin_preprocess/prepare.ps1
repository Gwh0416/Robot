param(
    [ValidateSet('ABC_D','D_D')][string]$Dataset = 'ABC_D',
    [ValidateRange(1, 32)][int]$NumWorkers = 6,
    [string]$Python = 'E:\Code\Miniconda\envs\Robot\python.exe',
    [switch]$Verify,
    [switch]$DryRun,
    [switch]$Smoke
)

$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$Options = @('--dataset', $Dataset.ToUpperInvariant(), '--workers', $NumWorkers)
if ($Verify) { $Options += '--verify' }
if ($DryRun) { $Options += '--dry-run' }
if ($Smoke) { $Options += '--smoke' }
Push-Location -LiteralPath $Repo
try {
    & $Python -B -u -m experiments.calvin_preprocess.prepare @Options
    if ($LASTEXITCODE -ne 0) { throw 'CALVIN preprocessing failed. Rerun the same command to resume.' }
}
finally {
    Pop-Location
}
