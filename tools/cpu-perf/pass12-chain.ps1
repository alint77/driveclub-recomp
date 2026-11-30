# Pass 12 (constant reuse with stream ordering points, 2-way memo, default on): build both, verify with
# BB_RING_DEDUP=2 (profiling build), and only with zero mismatches stage the release build and run the A/B.
# Progress in runs\pass12-chain.txt; runs\pass12-chain.done holds the outcome.
$perf = "$(Split-Path -Parent $PSScriptRoot)\cpu-perf"
$status = "$perf\runs\pass12-chain.txt"
$done = "$perf\runs\pass12-chain.done"
Remove-Item $done -ErrorAction SilentlyContinue
function Note([string] $text) { "$(Get-Date -Format HH:mm:ss) $text" | Out-File -Append -Encoding utf8 $status }

Note 'building'
& "$perf\build-both.ps1"
if ((Get-Content "$perf\build-both.done" -Raw).Trim() -ne '0') { Note 'build failed'; Set-Content $done 'build failed'; exit 1 }

Note 'verify run'
$profileExe = "$(Split-Path -Parent $PSScriptRoot)\driveclub-recomp\out\gpu-profile\DriveClubGame.exe"
& 'C:\msys64\clang64\bin\python.exe' "$perf\bench.py" ringdedup-verify-02 --exe $profileExe --seconds 20 --set BB_RING_DEDUP=2 *> "$perf\runs\ringdedup-verify-02.console.txt"
$last = Select-String -Path "$perf\runs\ringdedup-verify-02\game.log" -Pattern 'Ring dedup check: (\d+) reuses, (\d+) copies, (\d+) reuses' | Select-Object -Last 1
if (-not $last) { Note 'verify: no report'; Set-Content $done 'verify: no report'; exit 1 }
$g = $last.Matches[0].Groups
Note "verify: $($g[1].Value) reuses, $($g[2].Value) copies, $($g[3].Value) mismatches"
if ($g[3].Value -ne '0') { Set-Content $done "verify: $($g[3].Value) mismatches"; exit 1 }

$dst = "$perf\pass12-ringdedup-release"
New-Item -ItemType Directory -Force $dst | Out-Null
Copy-Item "$(Split-Path -Parent $PSScriptRoot)\driveclub-recomp\out\gpu\DriveClubGame.exe" "$dst\DriveClubGame.exe" -Force
Note "staged $((Get-FileHash "$dst\DriveClubGame.exe" -Algorithm SHA256).Hash)"
Note 'A/B'
& "$perf\ab-pairs.ps1" -Prefix pass12-ring -Switch BB_RING_DEDUP -Exe "$dst\DriveClubGame.exe" -Pairs 2 -Seconds 30
Note "A/B failed runs: $((Get-Content "$perf\runs\pass12-ring-ab.done" -Raw).Trim())"
Set-Content $done 'ok'
