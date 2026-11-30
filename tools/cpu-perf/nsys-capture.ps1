# Runs one bench.py --nsys capture through the elevated scheduled task (nsys needs administrator rights
# for CPU sampling), without a UAC prompt. One-time setup: nsys-task\install.ps1 (elevated).
#   powershell -File cpu-perf/nsys-capture.ps1 <label> [--option value ...]
# Allowed options (nsys-task\runner.ps1): --nvtx-level --nsys-seconds --seconds --warmup --nsys-hz
# --nsys-trace --nsys-ctxsw --set BB_X=v --exe. Defaults here: the profiling build, 20 s measured, the
# first 10 s traced.
param(
    [Parameter(Mandatory = $true, Position = 0)] [string] $Label,
    [Parameter(ValueFromRemainingArguments = $true)] [string[]] $Rest
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSCommandPath
$runs = Join-Path $root 'runs'
$exe = [System.IO.Path]::GetFullPath((Join-Path $root '../driveclub-recomp/out/gpu-profile/DriveClubGame.exe'))
$opts = @('--exe', $exe, '--seconds', '20', '--nsys-seconds', '10') + $Rest
$done = Join-Path $runs "$Label.done"
$console = Join-Path $runs "$Label.console.txt"
if (Test-Path (Join-Path $runs $Label)) { throw "run $Label exists" }
Remove-Item $done, $console -ErrorAction SilentlyContinue
Set-Content -Path (Join-Path $root 'nsys-job.txt') -Value (@($Label) + $opts) -Encoding ascii
schtasks /run /tn DriveclubNsysCapture | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'cannot start task DriveclubNsysCapture (run nsys-task\install.ps1 once, elevated)' }
$deadline = (Get-Date).AddMinutes(12)
while (-not (Test-Path $done)) {
    if ((Get-Date) -gt $deadline) { throw "no result after 12 minutes ($done)" }
    Start-Sleep -Seconds 3
}
Get-Content $console -ErrorAction SilentlyContinue
"task result: $(Get-Content $done)"
