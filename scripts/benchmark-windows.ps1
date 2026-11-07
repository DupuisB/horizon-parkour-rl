param([int]$Episodes = 5000, [int]$Repeats = 5, [int]$Cpu = 0)
. "$PSScriptRoot\windows-common.ps1"
Enable-NativeBuild
Push-Location $Project
try {
    Run '.\.venv\Scripts\python.exe' @('scripts/stage-windows.py')
    $stage = Join-Path $Project '.local\windows\horizon-41f822b659789780f58d32c63ddfb6887ea1b8bf'
    $source = Join-Path $Root 'horizon-rl-baseline\src\main.rs'
    Copy-Item -LiteralPath $source -Destination "$stage\crates\horizon-client\src\parkour-reference-benchmark.rs"
    $manifest = "$stage\crates\horizon-client\Cargo.toml"
    $text = [IO.File]::ReadAllText($manifest)
    if (!$text.Contains('name = "parkour-reference-benchmark"')) {
        $text += "`n[[bin]]`nname = `"parkour-reference-benchmark`"`npath = `"src/parkour-reference-benchmark.rs`"`n"
        [IO.File]::WriteAllText($manifest, $text)
    }
    $env:HORIZON_COMMIT = '41f822b659789780f58d32c63ddfb6887ea1b8bf'
    Run 'cargo' @('build','--locked','--profile','fast','--manifest-path',"$stage\Cargo.toml",'--target-dir','.local/windows/target','-p','horizon-client','--bin','parkour-reference-benchmark','--no-default-features')
    if ($Cpu -lt 0 -or $Cpu -gt 62) { throw 'Cpu must be between 0 and 62.' }
    $process = Get-Process -Id $PID
    $previousAffinity = $process.ProcessorAffinity
    try {
        $process.ProcessorAffinity = [IntPtr]([long]1 -shl $Cpu)
        Write-Host "Reference benchmark pinned to Windows logical CPU $Cpu"
        Run '.\.local\windows\target\fast\parkour-reference-benchmark.exe' @($env:HORIZON_RESOURCES,"$Episodes","$Repeats")
    } finally { $process.ProcessorAffinity = $previousAffinity }
} finally { Pop-Location }
