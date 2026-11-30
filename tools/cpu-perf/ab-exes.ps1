# Compares several executables on the same benchmark, rotating their order each round (round r starts with variant
# r mod n) so drift and warm caches favour none. Labels: runs\<Prefix>-<name>-<round>.
#   ab-exes.ps1 -Prefix ship -Names 'launcher;pass19;pass20' -Exes 'a.exe;b.exe;c.exe' [-Rounds 3] [-Seconds 10]
# Writes runs\<Prefix>-ab.log and, at the end, runs\<Prefix>-ab.done (failed run count). Summary: ab-exes-summary.py.
param(
    [Parameter(Mandatory = $true)] [string] $Prefix,
    [Parameter(Mandatory = $true)] [string] $Names,
    [Parameter(Mandatory = $true)] [string] $Exes,
    [int] $Rounds = 3,
    [int] $Seconds = 6,
    [string] $Base = ''
)
$perf = Split-Path -Parent $PSCommandPath
$python = 'C:\msys64\clang64\bin\python.exe'
$nameList = @($Names -split ';' | Where-Object { $_ })
$exeList = @($Exes -split ';' | Where-Object { $_ })
if ($nameList.Count -ne $exeList.Count) { throw 'Names and Exes differ in count' }
$baseArgs = @()
foreach ($kv in ($Base -split ';' | Where-Object { $_ })) { $baseArgs += '--set', $kv }
$log = Join-Path $perf "runs\$Prefix-ab.log"
$done = Join-Path $perf "runs\$Prefix-ab.done"
Remove-Item $done -ErrorAction SilentlyContinue
while (Get-Process DriveClubGame -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 5 }
$failed = 0
for ($r = 1; $r -le $Rounds; $r++) {
    for ($k = 0; $k -lt $nameList.Count; $k++) {
        $i = ($r - 1 + $k) % $nameList.Count
        $label = '{0}-{1}-{2:D2}' -f $Prefix, $nameList[$i], $r
        "=== $label $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
        $out = & $python (Join-Path $perf 'bench.py') $label --seconds $Seconds --thread-cpu --exe $exeList[$i] @baseArgs 2>&1
        $out | ForEach-Object { "$_" } | Out-File -Append -Encoding utf8 $log
        if ($LASTEXITCODE -ne 0) { $failed++ }
    }
}
Set-Content -Path $done -Value $failed -Encoding ascii
