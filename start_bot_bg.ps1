param(
    [string]$Token = $env:TELEGRAM_BOT_TOKEN,
    [switch]$ForceRestart = $true,
    [switch]$AtLogon
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root "pyembed\python.exe"
$workdir = Join-Path $root "files"
$botScript = Join-Path $workdir "bot.py"
$stdout = Join-Path $root "bot_stdout.log"
$stderr = Join-Path $root "bot_stderr.log"
$runtimeDir = Join-Path $root ".runtime"
$pidFile = Join-Path $runtimeDir "bot_bg.json"
$runnerFile = Join-Path $runtimeDir "bot_bg_runner.cmd"
$launcherLog = Join-Path $runtimeDir "start_bot_bg.log"
$envFile = Join-Path $workdir ".env"
$lockFile = Join-Path $workdir "bot.lock"

if ($AtLogon) {
    $ForceRestart = $false
    $mutex = New-Object System.Threading.Mutex($false, 'Local\GPTCryptoBotLogon')
    if (-not $mutex.WaitOne(0)) { exit 0 }
    # Dedicated short-lived powershell.exe owns this mutex until it exits.
}

if (-not (Test-Path $runtimeDir)) {
    New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null
}

function Get-BotPythonProcesses {
    try {
        $botScriptEscaped = [regex]::Escape($botScript)
        $matches = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'py.exe'" -ErrorAction Stop |
            Where-Object {
                $_.ExecutablePath -eq $python -and
                ([string]$_.CommandLine -match $botScriptEscaped -or
                 ($AtLogon -and [string]$_.CommandLine -match '(?i)(?:^|[\s"\\])bot\.py(?:["\s]|$)'))
            }
        $out = @()
        foreach ($match in $matches) {
            $proc = Get-Process -Id $match.ProcessId -ErrorAction SilentlyContinue
            if ($proc) {
                $out += $proc
            }
        }
        return @($out)
    } catch {
        if ($AtLogon) { throw }
        return @()
    }
}

function Get-LiveProcessById {
    param([Nullable[int]]$Pid)
    if (-not $Pid) {
        return $null
    }
    try {
        return Get-Process -Id ([int]$Pid) -ErrorAction Stop
    } catch {
        return $null
    }
}

function Write-LauncherLog {
    param([string]$Message)
    $ts = (Get-Date).ToString("o")
    Add-Content -Path $launcherLog -Encoding UTF8 -Value "$ts start_bot_bg: $Message"
}

function Read-TailText {
    param(
        [string]$Path,
        [int]$Lines = 40
    )
    if (-not (Test-Path $Path)) {
        return ""
    }
    try {
        return ((Get-Content -Path $Path -Tail $Lines -ErrorAction Stop) -join [Environment]::NewLine)
    } catch {
        return ""
    }
}

function Test-IsBotPid {
    param([int]$TargetPid)
    if (-not $TargetPid -or $TargetPid -le 0) {
        return $false
    }
    try {
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $TargetPid"
        if (-not $proc) {
            return $false
        }
        if ($proc.ExecutablePath -and ($proc.ExecutablePath -ne $python)) {
            return $false
        }
        if ($proc.CommandLine -and ($proc.CommandLine -notmatch [regex]::Escape($botScript))) {
            return $false
        }
        return $true
    } catch {
        return $false
    }
}

function Get-TokenFromEnvFile {
    param([string]$Path)
    if (-not (Test-Path $Path)) {
        return ""
    }
    try {
        foreach ($line in Get-Content -LiteralPath $Path) {
            $trimmed = $line.Trim()
            if (-not $trimmed -or $trimmed.StartsWith("#")) {
                continue
            }
            if ($trimmed.StartsWith("TELEGRAM_BOT_TOKEN=")) {
                return $trimmed.Substring("TELEGRAM_BOT_TOKEN=".Length).Trim()
            }
        }
    } catch {
        return ""
    }
    return ""
}

function Stop-StaleWrapper {
    if (-not (Test-Path $pidFile)) {
        return
    }
    try {
        $state = Get-Content $pidFile -Raw | ConvertFrom-Json
        foreach ($pid in @($state.wrapper_pid, $state.python_pid)) {
            if ($pid) {
                Stop-Process -Id $pid -Force -ErrorAction SilentlyContinue
            }
        }
    } catch {
    }
    Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
}

function Read-LockPid {
    if (-not (Test-Path $lockFile)) {
        return 0
    }
    try {
        return [int](Get-Content $lockFile -Raw).Trim()
    } catch {
        return 0
    }
}

function Stop-LockPid {
    param([int]$TargetPid)
    if (-not $TargetPid -or $TargetPid -le 0) {
        return
    }
    if (-not (Test-IsBotPid -TargetPid $TargetPid)) {
        Remove-Item $lockFile -Force -ErrorAction SilentlyContinue
        return
    }
    try {
        $proc = Get-Process -Id $TargetPid -ErrorAction Stop
        Stop-Process -Id $TargetPid -Force -ErrorAction SilentlyContinue
    } catch {
        # ignore
    }
    Remove-Item $lockFile -Force -ErrorAction SilentlyContinue
}

if (-not $Token) {
    $Token = Get-TokenFromEnvFile -Path $envFile
}

if (-not $Token) {
    throw "TELEGRAM_BOT_TOKEN is not set and was not found in files\\.env."
}

$existing = @(Get-BotPythonProcesses)
if ($AtLogon -and $existing.Count) {
    Write-LauncherLog "logon: already running pid=$($existing[0].Id)"
    exit 0
}
if ($existing.Count -gt 0) {
    if (-not $ForceRestart) {
        $existing |
            Select-Object Id, ProcessName, StartTime, Path |
            Format-Table -AutoSize
        exit 0
    }
    $existing | Stop-Process -Force -ErrorAction SilentlyContinue
}

$lockPid = Read-LockPid
if ($lockPid -gt 0 -and -not $AtLogon) {
    if (-not $ForceRestart) {
        [pscustomobject]@{
            PythonPid = $lockPid
            Note = "bot.lock exists"
        } | Format-List
        exit 0
    }
    Stop-LockPid -TargetPid $lockPid
}

if (-not $AtLogon) {
    Stop-StaleWrapper
    Start-Sleep -Seconds 1
    Remove-Item $stdout -Force -ErrorAction SilentlyContinue
    Remove-Item $stderr -Force -ErrorAction SilentlyContinue
    Remove-Item $launcherLog -Force -ErrorAction SilentlyContinue
} else {
    if (@(Get-BotPythonProcesses).Count) { exit 0 }
    Write-LauncherLog "logon: starting after process check"
}
Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
Remove-Item $runnerFile -Force -ErrorAction SilentlyContinue
Remove-Item $lockFile -Force -ErrorAction SilentlyContinue

$env:TELEGRAM_BOT_TOKEN = $Token
$env:PYTHONNOUSERSITE = "1"
Remove-Item Env:PYTHONUTF8 -ErrorAction SilentlyContinue

Write-LauncherLog "launch requested"

$runnerLines = @(
    "@echo off",
    "set PYTHONUTF8=",
    "set PYTHONNOUSERSITE=1",
    "cd /d $workdir",
    """$python"" ""$botScript"" 1>>""$stdout"" 2>>""$stderr"""
)
$runnerLines | Set-Content -Path $runnerFile -Encoding ASCII
Write-LauncherLog "runner file written: $runnerFile"

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = "cmd.exe"
$psi.Arguments = "/c `"$runnerFile`""
$psi.WorkingDirectory = $root
$psi.UseShellExecute = $true
$psi.WindowStyle = [System.Diagnostics.ProcessWindowStyle]::Hidden

$wrapper = [System.Diagnostics.Process]::Start($psi)
if (-not $wrapper -or -not $wrapper.Id) {
    Write-LauncherLog "Process.Start returned no wrapper process id"
    throw "Detached bot process did not start."
}

$wrapperPid = $wrapper.Id
Write-LauncherLog "wrapper launched pid=$wrapperPid"

$bot = $null
$launchObserved = $false
for ($i = 0; $i -lt 15; $i++) {
    Start-Sleep -Seconds 2
    $bot = Get-BotPythonProcesses | Sort-Object StartTime -Descending | Select-Object -First 1
    if ($bot) {
        Write-LauncherLog "bot python confirmed pid=$($bot.Id)"
        $launchObserved = $true
        break
    }
    if (-not $AtLogon -and (Test-Path $stderr)) {
        try {
            $stderrInfo = Get-Item $stderr -ErrorAction Stop
            if (((Get-Date) - $stderrInfo.LastWriteTime).TotalSeconds -le 15) {
                Write-LauncherLog "fresh stderr heartbeat observed without python pid confirmation"
                $launchObserved = $true
                break
            }
        } catch {
        }
    }
    if ($wrapper.HasExited) {
        Write-LauncherLog "wrapper exited before bot confirmation code=$($wrapper.ExitCode)"
        break
    }
    Write-LauncherLog "waiting for bot python attempt=$($i + 1)"
}

if (-not $launchObserved) {
    $stderrTail = Read-TailText -Path $stderr -Lines 60
    if ($stderrTail) {
        Write-LauncherLog "bot not confirmed, stderr tail: $stderrTail"
    } else {
        Write-LauncherLog "bot not confirmed, stderr empty"
    }
    throw "Bot python process did not start."
}

@{
    wrapper_pid = $wrapperPid
    python_pid = if ($bot) { $bot.Id } else { $null }
    started_at = (Get-Date).ToString("o")
    stdout = $stdout
    stderr = $stderr
} | ConvertTo-Json | Set-Content -Path $pidFile -Encoding UTF8

Write-LauncherLog "pid file written wrapper=$wrapperPid python=$(if ($bot) { $bot.Id } else { '' })"

[pscustomobject]@{
    WrapperPid = $wrapperPid
    PythonPid = if ($bot) { $bot.Id } else { $null }
    Stdout = $stdout
    Stderr = $stderr
} | Format-List
