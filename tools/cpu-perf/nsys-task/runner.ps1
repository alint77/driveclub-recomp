# Elevated side of the Nsight Systems capture task (scheduled task "DriveclubNsysCapture", installed by
# install.ps1 into C:\ProgramData\DriveclubNsys, which only administrators can change).
# It runs one job: cpu-perf\nsys-job.txt, written by cpu-perf\nsys-capture.ps1 without elevation. The job
# names a run label and bench.py options from a fixed allowlist; anything else is rejected. Results:
# runs\<label>.console.txt (output) and runs\<label>.done (bench.py exit code, or "rejected").
$ErrorActionPreference = 'Stop'
$root = "$(Split-Path -Parent (Split-Path -Parent $PSScriptRoot))"
$perf = Join-Path $root 'cpu-perf'
$runs = Join-Path $perf 'runs'
$job = Join-Path $perf 'nsys-job.txt'
$python = 'C:\msys64\clang64\bin\python.exe'

if (-not (Test-Path $job)) { exit 2 }
$lines = @(Get-Content $job | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne '' })
Remove-Item $job -Force
if ($lines.Count -lt 1) { exit 2 }
$label = $lines[0]
if ($label -notmatch '^[A-Za-z0-9._-]{1,64}$') { exit 3 }
$console = Join-Path $runs "$label.console.txt"
$done = Join-Path $runs "$label.done"

function Reject([string] $why) {
    Set-Content -Path $console -Value "rejected: $why" -Encoding utf8
    Set-Content -Path $done -Value 'rejected' -Encoding utf8
    exit 4
}

# Options come as pairs, one per line: --option, then its value.
$benchArgs = @()
for ($i = 1; $i -lt $lines.Count; $i += 2) {
    $opt = $lines[$i]
    if ($i + 1 -ge $lines.Count) { Reject "option $opt has no value" }
    $val = $lines[$i + 1]
    $ok = switch ($opt) {
        '--nvtx-level'   { $val -match '^[0-3]$' }
        '--nsys-seconds' { $val -match '^\d{1,2}(\.\d{1,2})?$' }
        '--seconds'      { $val -match '^\d{1,3}$' }
        '--warmup'       { $val -match '^\d{1,2}$' }
        '--nsys-hz'      { $val -match '^\d{3,4}$' }
        '--nsys-trace'   { $val -match '^[a-z0-9,-]{1,80}$' }
        '--nsys-ctxsw'   { $val -match '^(process-tree|none)$' }
        '--set'          { $val -match '^BB_[A-Z0-9_]{1,40}=[A-Za-z0-9._:,-]{0,80}$' }
        '--exe' {
            $full = [System.IO.Path]::GetFullPath($val)
            $full.StartsWith("$root\", [System.StringComparison]::OrdinalIgnoreCase) -and
                (Split-Path $full -Leaf) -eq 'DriveClubGame.exe' -and (Test-Path $full -PathType Leaf)
        }
        default { $false }
    }
    if (-not $ok) { Reject "option not allowed: $opt $val" }
    $benchArgs += $opt, $val
}

& $python (Join-Path $perf 'bench.py') $label --nsys @benchArgs *> $console
Set-Content -Path $done -Value "$LASTEXITCODE" -Encoding utf8
