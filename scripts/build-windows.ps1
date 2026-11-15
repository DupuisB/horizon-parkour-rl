param([switch]$Test, [switch]$PythonOnly)
. "$PSScriptRoot\windows-common.ps1"
Enable-NativeBuild
Push-Location $Project
try {
    $python = Join-Path $Project '.venv\Scripts\python.exe'
    if (!(Test-Path $python)) { throw 'Run setup-windows.ps1 first.' }
    $env:PYO3_PYTHON = $python
    Run $python @('-m','maturin','develop','--release','--locked')
    if ($PythonOnly) { return }
    Run 'uv' @('sync','--project','configs','--locked','--python','3.12.14')
    Run 'cargo' @('build','--locked','--manifest-path','rl-config/Cargo.toml')
    Run 'cargo' @('build','--locked','--release','--features','viewer','--bins')
    Run 'cargo' @('build','--locked','--bin','parkour-export')
    Run $python @('scripts/stage-windows.py')
    $env:HORIZON_COMMIT = '41f822b659789780f58d32c63ddfb6887ea1b8bf'
    $manifest = Join-Path $Project ".local\windows\horizon-$env:HORIZON_COMMIT\Cargo.toml"
    $target = Join-Path $Project '.local\windows\target'
    $action = if ($Test) { 'test' } else { 'build' }
    $arguments = @($action,'--locked','--profile','fast','--manifest-path',$manifest,'--target-dir',$target,'-p','horizon-client','--bin','horizon-client','--no-default-features','--features','serde_json/float_roundtrip')
    if ($Test) { $arguments += 'm8' }
    Run 'cargo' $arguments
} finally { Pop-Location }
