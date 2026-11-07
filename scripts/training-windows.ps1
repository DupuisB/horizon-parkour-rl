param([Parameter(ValueFromRemainingArguments=$true)][string[]]$TrainingArguments)
. "$PSScriptRoot\windows-common.ps1"
Push-Location $Project
try { Run (Join-Path $Project '.venv\Scripts\python.exe') (@('scripts/overnight.py') + $TrainingArguments) } finally { Pop-Location }
