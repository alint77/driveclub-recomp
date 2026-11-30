# Constant-reuse pass chain: build both, verify with BB_RING_DEDUP=2 (profiling build), and only with zero
# mismatches stage the release build and run the BB_RING_DEDUP A/B.
#   ring-chain.ps1 -Pass pass13 -Verify ringdedup-verify-04 [-Pairs 2] [-Seconds 30]
# Progress in runs\<pass>-chain.txt; runs\<pass>-chain.done holds the outcome.
param([Parameter(Mandatory = $true)] [string] $Pass, [Parameter(Mandatory = $true)] [string] $Verify,
      [int] $Pairs = 2, [int] $Seconds = 30)
$perf = "$(Split-Path -Parent $PSScriptRoot)\cpu-perf"
$status = "$perf\runs\$Pass-chain.txt"
$done = "$perf\runs\$Pass-chain.done"
Remove-Item $done -ErrorAction SilentlyContinue
function Note([string] $text) { "$(Get-Date -Format HH:mm:ss) $text" | Out-File -Append -Encoding utf8 $status }

Note 'building'
& "$perf\build-both.ps1"
if ((Get-Content "$perf\build-both.done" -Raw).Trim() -ne '0') { Note 'build failed'; Set-Content $done 'build failed'; exit 1 }

Note 'verify run'
$profileExe = "$(Split-Path -Parent $PSScriptRoot)\driveclub-recomp\out\gpu-profile\DriveClubGame.exe"
& 'C:\msys64\clang64\bin\python.exe' "$perf\bench.py" $Verify --exe $profileExe --seconds 20 --set BB_RING_DEDUP=2 *> "$perf\runs\$Verify.console.txt"
$last = Select-String -Path "$perf\runs\$Verify\game.log" -Pattern 'Ring dedup check: (\d+) reuses, (\d+) copies, (\d+) reuses' | Select-Object -Last 1
if (-not $last) { Note 'verify: no report'; Set-Content $done 'verify: no report'; exit 1 }
$g = $last.Matches[0].Groups
Note "verify: $($g[1].Value) reuses, $($g[2].Value) copies, $($g[3].Value) mismatches"
if ($g[3].Value -ne '0') { Set-Content $done "verify: $($g[3].Value) mismatches"; exit 1 }

$dst = "$perf\$Pass-ringdedup-release"
New-Item -ItemType Directory -Force $dst | Out-Null
Copy-Item "$(Split-Path -Parent $PSScriptRoot)\driveclub-recomp\out\gpu\DriveClubGame.exe" "$dst\DriveClubGame.exe" -Force
Note "staged $((Get-FileHash "$dst\DriveClubGame.exe" -Algorithm SHA256).Hash)"
Note 'A/B'
& "$perf\ab-pairs.ps1" -Prefix "$Pass-ring" -Switch BB_RING_DEDUP -Exe "$dst\DriveClubGame.exe" -Pairs $Pairs -Seconds $Seconds
Note "A/B failed runs: $((Get-Content "$perf\runs\$Pass-ring-ab.done" -Raw).Trim())"
Set-Content $done 'ok'
