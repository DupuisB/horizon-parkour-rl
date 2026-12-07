param([switch]$Graphics)
. "$PSScriptRoot\windows-common.ps1"
Enable-NativeBuild
Push-Location $Project
try {
    $python = Join-Path $Project '.venv\Scripts\python.exe'
    $env:PYO3_PYTHON = $python
    Run $python @('-m','ruff','check','python/horizon_parkour','scripts','research')
    Run $python @('-m','ty','check')
    Run $python @('-m','unittest','discover','-s','tests/rewards','-v')
    Run 'cargo' @('metadata','--locked','--no-deps','--format-version','1') | Out-Null
    Run 'cargo' @('fmt','--all','--','--check')
    Run 'cargo' @('fmt','--manifest-path','rl-config/Cargo.toml','--','--check')
    $nativeFiles = @(Get-ChildItem "$Project\native\parkour-ai\*.rs" | ForEach-Object { $_.FullName })
    Run 'rustfmt' (@('--edition','2024','--config','skip_children=true','--check') + $nativeFiles)
    Run 'cargo' @('clippy','--locked','--all-targets','--features','python','--','-D','warnings')
    Run 'cargo' @('test','--locked','--manifest-path','rl-config/Cargo.toml')
    Run 'cargo' @('test','--locked','--features','horizon')
    Run 'cargo' @('test','--locked','--features','python','--lib','python::tests')
    Run $python @('-m','unittest','discover','-s','tests/config','-v')
    Run $python @('-m','unittest','discover','-s','tests/training','-v')
    Run $python @('-m','unittest','discover','-s','tests/python','-v')
    Run $python @('-m','unittest','discover','-s','tests/ppo','-v')
    & "$PSScriptRoot\build-windows.ps1" -Test
    if ($Graphics) {
        Run $python @('tests/graphics/studio_e2e_windows.py','.local/windows/acceptance-control.json','artifacts/windows/graphics')
    }
    Write-Host 'Automated Windows verification passed.'
} finally { Pop-Location }
