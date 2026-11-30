# Fresh PGO profile for the current code: instrumented build (out\gpu-pgo-gen), three training races, merge into
# pgo-ivy\default.profdata (the old profile kept under pgo-ivy\old-<date>), release rebuild (out\gpu) and staging as
# cpu-perf\<Stage>\DriveClubGame.exe, then a default-settings smoke race. Progress: runs\pgo-refresh.txt;
# runs\pgo-refresh.done holds "ok" or what failed.
param([string] $Stage = 'pass20-pgo-release')
$root = "$(Split-Path -Parent $PSScriptRoot)"
$perf = "$root\cpu-perf"
$src = "$root\driveclub-recomp"
$pgo = "$src\pgo-ivy"
$status = "$perf\runs\pgo-refresh.txt"
$done = "$perf\runs\pgo-refresh.done"
$python = 'C:\msys64\clang64\bin\python.exe'
Remove-Item $done, $status -ErrorAction SilentlyContinue
function Note([string] $text) { "$(Get-Date -Format HH:mm:ss) $text" | Out-File -Append -Encoding utf8 $status }
function Fail([string] $text) { Note "FAILED: $text"; Set-Content $done "failed: $text"; exit 1 }
$env:PATH = 'C:/msys64/clang64/bin;' + $env:PATH

function Build([string] $dir, [string] $log) {
    $p = Start-Process cmake -NoNewWindow -Wait -PassThru -ArgumentList @('--build', "$src/out/$dir", '--target', 'DriveClubGame', '--parallel', '6') `
        -RedirectStandardOutput "$perf\runs\$log.txt" -RedirectStandardError "$perf\runs\$log.err.txt"
    return $p.ExitCode
}

try {
    # 1. Instrumented build at the release optimization level.
    Note 'configuring instrumented build (-O3, like release)'
    $c = Start-Process cmake -NoNewWindow -Wait -PassThru -ArgumentList @('-S', "$src/gpu", '-B', "$src/out/gpu-pgo-gen",
        '"-DCMAKE_C_FLAGS_RELWITHDEBINFO=-O3 -g -DNDEBUG"', '"-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-O3 -g -DNDEBUG"') `
        -RedirectStandardOutput "$perf\runs\pgo-gen-configure.txt" -RedirectStandardError "$perf\runs\pgo-gen-configure.err.txt"
    if ($c.ExitCode -ne 0) { Fail "configure $($c.ExitCode)" }
    Note 'building instrumented'
    if ((Build 'gpu-pgo-gen' 'pgo-gen-build') -ne 0) { Fail 'instrumented build' }

    # 2. Keep the old profile.
    $old = "$pgo\old-$(Get-Date -Format yyyyMMdd-HHmm)"
    New-Item -ItemType Directory -Force $old | Out-Null
    Get-ChildItem $pgo -File | Move-Item -Destination $old
    Note "old profile moved to $old"

    # 3. Training races (instrumented binary; each writes <name>_<signature>.profraw every 30 s).
    $exe = "$src\out\gpu-pgo-gen\DriveClubGame.exe"
    $runs = @(
        @{ name = 'race8'; seconds = 60; sets = @() },
        @{ name = 'race8native'; seconds = 40; sets = @('--set', 'BB_AA_SCALE=native') },
        @{ name = 'solo'; seconds = 40; sets = @('--set', 'BB_BENCHMARK=track=canada_road_circuit_02_n,car=fe_458,mode=TimeTrial,tod=12,weather=Clear,warmup=8,seconds=40,timeout=180') }
    )
    $stamp = Get-Date -Format HHmm
    foreach ($r in $runs) {
        Note "training $($r.name)"
        $env:LLVM_PROFILE_FILE = "$pgo\$($r.name)_%m.profraw"
        & $python "$perf\bench.py" "pgo-train-$($r.name)-$stamp" --exe $exe --seconds $r.seconds @($r.sets) *> "$perf\runs\pgo-train-$($r.name)-$stamp.console.txt"
        Note "  exit $LASTEXITCODE"
    }
    Remove-Item Env:\LLVM_PROFILE_FILE
    $raw = @(Get-ChildItem $pgo -Filter *.profraw)
    if ($raw.Count -lt 3) { Fail "only $($raw.Count) profraw files" }
    Note "profiles: $(($raw | ForEach-Object { "$($_.Name) $([int]($_.Length/1KB)) KiB" }) -join ', ')"

    # 4. Merge.
    $m = Start-Process llvm-profdata -NoNewWindow -Wait -PassThru -ArgumentList (@('merge', '-output', "$pgo\default.profdata") + ($raw | ForEach-Object { $_.FullName })) `
        -RedirectStandardOutput "$perf\runs\pgo-merge.txt" -RedirectStandardError "$perf\runs\pgo-merge.err.txt"
    if ($m.ExitCode -ne 0) { Fail 'merge' }
    Note "merged default.profdata $([int]((Get-Item "$pgo\default.profdata").Length/1KB)) KiB"

    # 5. Release rebuild with the new profile, staged.
    Note 'building release with the new profile'
    # CMakeLists folds the profile checksum into the flags, so this recompiles everything; check it did.
    $before = (Get-FileHash "$src\out\gpu\DriveClubGame.exe" -Algorithm SHA256).Hash
    if ((Build 'gpu' 'pgo-release-build') -ne 0) { Fail 'release build' }
    $dst = "$perf\$Stage"
    New-Item -ItemType Directory -Force $dst | Out-Null
    Copy-Item "$src\out\gpu\DriveClubGame.exe" "$dst\DriveClubGame.exe" -Force
    $hash = (Get-FileHash "$dst\DriveClubGame.exe" -Algorithm SHA256).Hash
    if ($hash -eq $before) { Fail 'release executable unchanged: the new profile was not used' }
    Note "staged $Stage $hash"
    $unprofiled = (Select-String -Path "$perf\runs\pgo-release-build.txt", "$perf\runs\pgo-release-build.err.txt" -Pattern 'profile-instr-(out-of-date|unprofiled|missing)|hash mismatch' -ErrorAction SilentlyContinue | Measure-Object).Count
    Note "release build profile warnings: $unprofiled"

    # 6. Default-settings smoke race.
    Note 'smoke race'
    & $python "$perf\bench.py" "$Stage-smoke" --exe "$dst\DriveClubGame.exe" --seconds 10 --thread-cpu *> "$perf\runs\$Stage-smoke.console.txt"
    Note "smoke exit $LASTEXITCODE"
    Set-Content $done 'ok'
} catch {
    Fail "$_"
}
