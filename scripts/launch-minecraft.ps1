param([string]$World = 'Parkour-Windows', [string[]]$ClientArguments = @())
. "$PSScriptRoot\windows-common.ps1"
$binary = Join-Path $Project '.local\windows\target\fast\horizon-client.exe'
$python = Join-Path $Project '.venv\Scripts\python.exe'
$exporter = Join-Path $Project 'target\debug\parkour-export.exe'
foreach ($path in @($binary,$python,$exporter,"$env:HORIZON_RESOURCES\horizon-resources.json")) {
    if (!(Test-Path $path)) { throw "Missing $path. Run setup-windows.ps1 and build-windows.ps1." }
}
$game = Join-Path $Project '.local\windows\game'
New-Item -ItemType Directory -Force $game | Out-Null
$env:PARKOUR_EXPORTER = $exporter
$env:PARKOUR_EXPORT_DIR = Join-Path $Project 'artifacts\courses'
$env:PARKOUR_REPLAY_DIR = Join-Path $Project 'artifacts\replays'
$env:PARKOUR_TRAIN_PYTHON = $python
$env:PARKOUR_TRAIN_HELPER = Join-Path $Project 'scripts\horizon_training.py'
$env:PARKOUR_TRAIN_DIR = Join-Path $Project 'artifacts\horizon-training'
$env:PARKOUR_TRAIN_CONTROL = Join-Path $Project '.local\m8c2-training'
$env:PARKOUR_EXPERIMENT_DIR = Join-Path $Project 'artifacts'
New-Item -ItemType Directory -Force $env:PARKOUR_EXPORT_DIR,$env:PARKOUR_REPLAY_DIR | Out-Null
$arguments = @('--resources',$env:HORIZON_RESOURCES,'--game-dir',$game,'--home',$game,'--world',$World,'--seed','42','--creative','--render-distance','4') + $ClientArguments
Write-Host "Launching native Horizon. Log: $game\logs\latest.log"
Push-Location $Project
try { Run $binary $arguments } finally { Pop-Location }
