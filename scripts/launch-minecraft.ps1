param(
    [string]$World = 'Parkour-Windows',
    [string[]]$ClientArguments = @(),
    [switch]$Title,
    [string]$ArchiveRoot,
    [string]$ReplayRoot
)
. "$PSScriptRoot\windows-common.ps1"
$binary = Join-Path $Project '.local\windows\target\fast\horizon-client.exe'
$python = Join-Path $Project '.venv\Scripts\python.exe'
$exporter = Join-Path $Project 'target\debug\parkour-export.exe'
$game = Join-Path $Project '.local\windows\game'
$resources = $env:HORIZON_RESOURCES
$logHome = $null
$playerDir = $null
for ($i = 0; $i -lt $ClientArguments.Count - 1; $i++) {
    switch -CaseSensitive ($ClientArguments[$i]) {
        '--game-dir' { $game = $ClientArguments[++$i] }
        '--gameDir' { $game = $ClientArguments[++$i] }
        '--home' {
            $i++
            if ($null -eq $logHome) { $logHome = $ClientArguments[$i] }
        }
        '--player-dir' {
            $i++
            if ($null -eq $playerDir) { $playerDir = $ClientArguments[$i] }
        }
        '--resources' { $resources = $ClientArguments[++$i] }
    }
}
function Resolve-LaunchPath([string]$Path) {
    if (![IO.Path]::IsPathRooted($Path)) { $Path = Join-Path $Project $Path }
    return [IO.Path]::GetFullPath($Path)
}
$resources = Resolve-LaunchPath $resources
if (!(Test-Path -LiteralPath (Join-Path $resources 'horizon-resources.json') -PathType Leaf)) {
    throw "Missing Minecraft 26.3 resource bundle. Copy the full prepared bundle to '$resources' or pass --resources with its folder in -ClientArguments. See docs/WINDOWS.md."
}
foreach ($path in @($binary,$python,$exporter)) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Run setup-windows.ps1 and build-windows.ps1. Required file is missing: $path"
    }
}
$env:HORIZON_RESOURCES = $resources
$env:PARKOUR_EXPORTER = $exporter
$env:PARKOUR_EXPORT_DIR = Join-Path $Project 'artifacts\courses'
$env:PARKOUR_REPLAY_DIR = if ($ReplayRoot) {
    Resolve-LaunchPath $ReplayRoot
} else { Join-Path $Project 'artifacts\replays' }
$env:PARKOUR_TRAIN_PYTHON = $python
$env:PARKOUR_TRAIN_HELPER = Join-Path $Project 'scripts\horizon_training.py'
$env:PARKOUR_TRAIN_DIR = Join-Path $Project 'artifacts\horizon-training'
$legacyControl = Join-Path $Project '.local\m8c2-training'
$studioControl = Join-Path $Project '.local\studio-training'
$env:PARKOUR_TRAIN_CONTROL = if (Test-Path -LiteralPath $legacyControl -PathType Container) {
    $legacyControl
} else { $studioControl }
$env:PARKOUR_EXPERIMENT_DIR = if ($ArchiveRoot) {
    Resolve-LaunchPath $ArchiveRoot
} else { Join-Path $Project 'artifacts' }
$imports = Join-Path $env:PARKOUR_EXPORT_DIR '_imports'
$exports = Join-Path $env:PARKOUR_EXPORT_DIR '_exports'
New-Item -ItemType Directory -Force $imports,$exports,$env:PARKOUR_REPLAY_DIR | Out-Null
$arguments = @('--resources',$resources,'--game-dir',$game,'--render-distance','4')
if (!$Title) { $arguments += @('--world',$World,'--seed','42','--creative') }
if ($null -eq $logHome) {
    $logHome = $game
    $arguments += @('--home',(Resolve-LaunchPath $logHome))
}
$arguments += $ClientArguments
$logRoot = if ($null -ne $playerDir) { $playerDir } else { $logHome }
$logPath = Join-Path (Resolve-LaunchPath $logRoot) 'logs\latest.log'
Write-Host "Launching native Horizon. Log: $logPath"
Push-Location $Project
try { Run $binary $arguments } finally { Pop-Location }
