# Alternating same-binary A/B: N pairs of release benchmark races with one BB_ switch off/on.
#   powershell -File cpu-perf/ab-pairs.ps1 -Prefix pass10-async -Switch BB_ASYNC_SUBMIT -Exe <path> [-Pairs 5] [-Seconds 45]
# The order alternates per pair (off,on / on,off / ...) so slow drift does not favour one side.
# Writes runs\<prefix>-ab.log and, at the end, runs\<prefix>-ab.done.
param(
    [Parameter(Mandatory = $true)] [string] $Prefix,
    [Parameter(Mandatory = $true)] [string] $Switch,
    [Parameter(Mandatory = $true)] [string] $Exe,
    [int] $Pairs = 3,
    [int] $FirstPair = 1,
    [int] $Seconds = 6,
    [string] $Off = '0',
    [string] $On = '1',
    # Settings for both sides, 'BB_A=1;BB_B=2' (one string: -File does not pass arrays).
    [string] $Base = ''
)
$baseArgs = @()
foreach ($kv in ($Base -split ';' | Where-Object { $_ })) { $baseArgs += '--set', $kv }
# A game still running (an earlier runner's race) finishes first.
while (Get-Process DriveClubGame -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 5 }
$perf = Split-Path -Parent $PSCommandPath
$python = 'C:\msys64\clang64\bin\python.exe'
$log = Join-Path $perf "runs\$Prefix-ab.log"
$done = Join-Path $perf "runs\$Prefix-ab.done"
Remove-Item $done -ErrorAction SilentlyContinue
$failed = 0
for ($p = $FirstPair; $p -le $Pairs; $p++) {
    $order = if ($p % 2 -eq 1) { @('off', 'on') } else { @('on', 'off') }
    foreach ($side in $order) {
        $value = if ($side -eq 'on') { $On } else { $Off }
        $label = '{0}-{1}-{2:D2}' -f $Prefix, $side, $p
        "=== $label $Switch=$value $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
        $out = & $python (Join-Path $perf 'bench.py') $label --seconds $Seconds --thread-cpu --exe $Exe @baseArgs --set "$Switch=$value" 2>&1
        $out | ForEach-Object { "$_" } | Out-File -Append -Encoding utf8 $log
        if ($LASTEXITCODE -ne 0) { $failed++ }
    }
}
Set-Content -Path $done -Value $failed -Encoding ascii
