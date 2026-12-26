$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot 'start_bot_bg.ps1'
$errors = $null
$null = [System.Management.Automation.Language.Parser]::ParseFile($launcher, [ref]$null, [ref]$errors)
if ($errors) { throw $errors[0] }
$dir = Join-Path $env:TEMP ('bot-launch-' + [guid]::NewGuid())
$null = New-Item -ItemType Directory -Path "$dir\files", "$dir\.runtime"
(Get-Content $launcher -Raw).Replace('$wrapper = [System.Diagnostics.Process]::Start($psi)', 'exit 0') |
    Set-Content "$dir\start_bot_bg.ps1"
Set-Content "$dir\files\bot.lock" '12345'
Set-Content "$dir\bot_stderr.log" 'preserve'
Set-Content "$dir\files\.env" 'TELEGRAM_BOT_TOKEN=fake'
$probe = @'
$ErrorActionPreference = 'Stop'
function Get-CimInstance {
    if ($env:PROBE -eq 'error') { throw 'CIM unavailable' }
    if ($env:PROBE -eq 'live') {
        [pscustomobject]@{ExecutablePath="$PSScriptRoot\pyembed\python.exe";CommandLine="python.exe bot.py";ProcessId=$PID}
    }
}
function Stop-Process { throw 'unexpected kill' }
try { & "$PSScriptRoot\start_bot_bg.ps1" -AtLogon }
catch { if ($env:PROBE -eq 'error' -and $_.Exception.Message -eq 'CIM unavailable') { exit 0 }; throw }
if (-not $?) { exit 1 }
'@
Set-Content "$dir\probe.ps1" $probe
foreach ($case in @('live','error','stale')) {
    $env:PROBE = $case
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$dir\probe.ps1" 2>&1 | Out-Null
    if ($LASTEXITCODE) { throw "failed $case" }
    if ((Get-Content "$dir\bot_stderr.log") -ne 'preserve') { throw 'logs lost' }
    if ((Test-Path "$dir\files\bot.lock") -ne ($env:PROBE -ne 'stale')) { throw $env:PROBE }
    if ($env:PROBE -eq 'live' -and !(Select-String -Quiet -Path "$dir\.runtime\start_bot_bg.log" -Pattern 'already running')) { throw 'duplicate' }
}
Write-Output 'PASS live, CIM error, stale PID'
