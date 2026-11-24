param([switch]$SkipBuild)
. "$PSScriptRoot\windows-common.ps1"
Push-Location $Project
try {
    foreach ($tool in @('git','rustup','uv')) {
        if (!(Get-Command $tool -ErrorAction SilentlyContinue)) { throw "Missing $tool. Install it from its official distribution and rerun setup." }
    }
    Run 'rustup' @('toolchain','install','1.99.1','--profile','minimal','--component','rustfmt','--component','clippy')
    Run 'uv' @('python','install','3.12.14')
    # Preserve the editable native package installed by maturin. All declared
    # dependencies still resolve to the checked-in lockfile's exact versions.
    Run 'uv' @('sync','--locked','--no-install-project','--inexact','--group','ppo','--python','3.12.14')
    $sdkRoot = Join-Path $script:ResourcesRoot 'windows-sdk'
    $version = '10.0.26100.9457'
    $packages = @{
        'microsoft.windows.sdk.cpp' = '1C8B332ABBA402808880DDBA4D70E663F834DED44CF4771A2C191E9485E7CDCD'
        'microsoft.windows.sdk.cpp.x64' = '52BD17C63D3B6D268F385C358F34D0EB595B9C1DEB3273855ABD2EC5C095D132'
    }
    New-Item -ItemType Directory -Force $sdkRoot | Out-Null
    $prevProgress = $ProgressPreference
    $ProgressPreference = 'SilentlyContinue'
    try {
        foreach ($package in $packages.Keys) {
            $zip = Join-Path $sdkRoot "$package.zip"
            if (!(Test-Path $zip)) {
                Invoke-WebRequest "https://api.nuget.org/v3-flatcontainer/$package/$version/$package.$version.nupkg" -OutFile $zip
            }
            if ((Get-FileHash $zip).Hash -ne $packages[$package]) { throw "SDK checksum mismatch: $zip" }
            if (!(Test-Path "$sdkRoot\$package")) { Expand-Archive -LiteralPath $zip -DestinationPath "$sdkRoot\$package" }
        }
    } finally { $ProgressPreference = $prevProgress }
    Enable-NativeBuild
    $probe = Join-Path $Project '.local\windows\probe'
    New-Item -ItemType Directory -Force $probe | Out-Null
    'int main(void) { return 0; }' | Set-Content "$probe\probe.c"
    Run 'cl.exe' @('/nologo',"$probe\probe.c","/Fo$probe\probe.obj","/Fe$probe\probe.exe")
    Run "$probe\probe.exe" @()
    $pin = & git -C $script:HorizonDir rev-parse HEAD
    if ($pin -ne '41f822b659789780f58d32c63ddfb6887ea1b8bf') { throw 'The Horizon reference is not at the required pin.' }
    if ($script:InstanceRoot -eq $Root) {
        $wrappers = @{
            'setup-windows' = 'param([switch]$SkipBuild)'
            'build-windows' = 'param([switch]$Test, [switch]$PythonOnly)'
            'launch-minecraft' = 'param([string]$World = ''Parkour-Windows'', [string[]]$ClientArguments = @())'
            'verify-windows' = 'param([switch]$Graphics, [switch]$Integrity)'
            'training-windows' = 'param([Parameter(ValueFromRemainingArguments=$true)][string[]]$TrainingArguments)'
            'benchmark-windows' = 'param([int]$Episodes = 5000, [int]$Repeats = 5, [int]$Cpu = 0)'
        }
        foreach ($name in $wrappers.Keys) {
            $body = $wrappers[$name] + "`n& `"`$PSScriptRoot\horizon-parkour-rl\scripts\$name.ps1`" @PSBoundParameters`n"
            [IO.File]::WriteAllText((Join-Path $Root "$name.ps1"), $body)
        }
    }
    $control = Join-Path $Project '.local\m8c2-training'
    if (!(Test-Path "$control\latest.json") -and (Test-Path "$Root\migration\linux-controller\latest.json")) {
        New-Item -ItemType Directory -Force $control | Out-Null
        Copy-Item -LiteralPath "$Root\migration\linux-controller\latest.json" -Destination "$control\latest.json"
    }
    if (!(Test-Path -LiteralPath "$env:HORIZON_RESOURCES\horizon-resources.json" -PathType Leaf)) {
        throw "Copy the full prepared Minecraft 26.3 bundle to '$env:HORIZON_RESOURCES' and rerun setup. See docs/HORIZON_INTEGRATION.md."
    }
    if ($SkipBuild) {
        Run 'uv' @('sync','--project','configs','--locked','--python','3.12.14')
    } else {
        & "$PSScriptRoot\build-windows.ps1"
    }
    Write-Host 'Native Windows setup passed.'
} finally { Pop-Location }
