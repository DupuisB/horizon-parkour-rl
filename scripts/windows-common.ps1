$ErrorActionPreference = 'Stop'
$script:Project = Split-Path $PSScriptRoot -Parent
$script:Root = Split-Path $Project -Parent
$script:InRepoInstance = Join-Path $Project 'minecraft'
$script:InstanceRoot = if (Test-Path $script:InRepoInstance) { $script:InRepoInstance } else { $script:Root }
$script:HorizonDir = if ($env:HORIZON_DIR) { $env:HORIZON_DIR } else { Join-Path $script:InstanceRoot 'horizon' }
$script:ResourcesRoot = Join-Path $script:InstanceRoot 'resources'
$env:PYTHONUTF8 = '1'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $script:ResourcesRoot 'python'
if (!$env:HORIZON_RESOURCES) {
    $env:HORIZON_RESOURCES = Join-Path $script:ResourcesRoot '26.3'
}
$env:RUST_TEST_THREADS = '1'
$env:CARGO_BUILD_JOBS = '4'
$env:HORIZON_TELEMETRY_URL = 'off'
$env:HORIZON_NO_DISCORD = '1'
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:USERPROFILE\.local\bin;$env:PATH"
$pythonRuntime = Join-Path $env:UV_PYTHON_INSTALL_DIR 'cpython-3.12.14-windows-x86_64-none'
if (Test-Path "$pythonRuntime\python312.dll") { $env:PATH = "$pythonRuntime;$env:PATH" }
function Run([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE" }
}
function Enable-NativeBuild {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (!(Test-Path $vswhere)) { throw 'Install Visual Studio C++ Build Tools, including x64 tools and a Windows SDK.' }
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (!$vs) { throw 'Visual Studio x64 C++ tools are missing.' }
    $vc = Get-ChildItem "$vs\VC\Tools\MSVC" -Directory | Sort-Object Name -Descending | Select-Object -First 1
    $sdk = Join-Path $script:ResourcesRoot 'windows-sdk\microsoft.windows.sdk.cpp\c'
    $sdkArch = Join-Path $script:ResourcesRoot 'windows-sdk\microsoft.windows.sdk.cpp.x64\c'
    if (Test-Path "$sdk\Include") {
        $ver = (Get-ChildItem "$sdk\Include" -Directory | Sort-Object Name -Descending | Select-Object -First 1).Name
        $libRoot = $sdkArch
    } else {
        $sdk = "${env:ProgramFiles(x86)}\Windows Kits\10"
        $ver = (Get-ChildItem "$sdk\Include" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1).Name
        $libRoot = "$sdk\Lib\$ver"
    }
    if (!$ver -or !(Test-Path "$libRoot\um\x64\kernel32.lib")) { throw 'Windows SDK libraries are missing. Run setup-windows.ps1.' }
    $env:PATH = "$($vc.FullName)\bin\Hostx64\x64;$sdk\bin\$ver\x64;$env:PATH"
    $env:RC_PATH = "$sdk\bin\$ver\x64\rc.exe"
    $env:INCLUDE = "$($vc.FullName)\include;$sdk\Include\$ver\ucrt;$sdk\Include\$ver\shared;$sdk\Include\$ver\um;$sdk\Include\$ver\winrt"
    $env:LIB = "$($vc.FullName)\lib\x64;$libRoot\ucrt\x64;$libRoot\um\x64"
    $env:CARGO_NET_GIT_FETCH_WITH_CLI = 'true'
    if (Test-Path (Join-Path $script:HorizonDir '.git')) {
        $env:GIT_CONFIG_COUNT = '1'
        $env:GIT_CONFIG_KEY_0 = "url.file:///$($script:HorizonDir.Replace('\','/')).insteadOf"
        $env:GIT_CONFIG_VALUE_0 = 'https://github.com/ludovic111/horizon.git'
    }
}
