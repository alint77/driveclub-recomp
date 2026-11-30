# Builds the NVTX profiling build and the release build one after the other (detached-friendly).
# Writes cpu-perf/build-both.log and cpu-perf/build-both.done (0 = both succeeded).
$ErrorActionPreference = 'Continue'
$root = "$(Split-Path -Parent $PSScriptRoot)"
$log = "$root/cpu-perf/build-both.log"
$done = "$root/cpu-perf/build-both.done"
Remove-Item $done -ErrorAction SilentlyContinue
$env:PATH = 'C:/msys64/clang64/bin;' + $env:PATH
$rc = 0
foreach ($dir in 'gpu-profile', 'gpu') {
    "=== $dir $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
    cmake --build "$root/driveclub-recomp/out/$dir" --target DriveClubGame --parallel 6 *>> $log
    if ($LASTEXITCODE -ne 0) { $rc = $LASTEXITCODE; "=== $dir FAILED ($rc)" | Out-File -Append -Encoding utf8 $log; break }
    "=== $dir ok $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
}
Set-Content -Path $done -Value $rc -Encoding ascii
