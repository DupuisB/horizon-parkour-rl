param([switch]$Graphics, [switch]$Integrity)
. "$PSScriptRoot\windows-common.ps1"
Enable-NativeBuild
Push-Location $Project
try {
    $python = Join-Path $Project '.venv\Scripts\python.exe'
    $env:PYO3_PYTHON = $python
    Run $python @('-m','unittest','discover','-s','tests/rewards','-v')
    Run 'cargo' @('metadata','--locked','--no-deps','--format-version','1') | Out-Null
    Run 'cargo' @('fmt','--all','--','--check')
    $nativeFiles = @(Get-ChildItem "$Project\native\parkour-ai\*.rs" | ForEach-Object { $_.FullName })
    Run 'rustfmt' (@('--edition','2024','--config','skip_children=true','--check') + $nativeFiles)
    Run 'cargo' @('clippy','--locked','--all-targets','--features','python','--','-D','warnings')
    Run 'cargo' @('test','--locked','--features','horizon')
    Run 'cargo' @('test','--locked','--features','python','--lib','python::tests')
    Run 'cargo' @('build','--locked','--features','horizon','--example','python-oracle','--bin','parkour-reachability','--bin','parkour-benchmark')
    Run $python @('-m','unittest','discover','-s','tests/archive','-v')
    Run $python @('-m','unittest','discover','-s','tests/python','-v')
    Run $python @('-m','unittest','discover','-s','tests/ppo','-v')
    Run 'cargo' @('test','--locked','--features','viewer','--bin','replay-viewer')
    Run 'cargo' @('clippy','--locked','--features','viewer','--bin','replay-viewer','--tests','--','-D','warnings')
    Run '.\target\debug\parkour-benchmark.exe' @('check','benchmark/m5b2-v1')
    & "$PSScriptRoot\build-windows.ps1" -Test
    if ($Integrity) { Run $python @('scripts/verify-migration.py') }
    if ($Graphics) {
        Run $python @('tests/graphics/m8c3_windows.py','.local/windows/acceptance-control.json','artifacts/windows/graphics')
    }
    Write-Host 'Automated Windows verification passed. Physical mouse acceptance is recorded separately.'
} finally { Pop-Location }
