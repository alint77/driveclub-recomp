# Release rebuild with the current profile (must change the executable), staged as <Stage>, smoke race, then a
# rotating comparison launcher (staged copy) / pass19 / <Stage>. Progress runs\ship-check.txt, outcome
# runs\ship-check.done.
param([string] $Stage = 'pass20-pgo-release', [int] $Rounds = 3)
$root = "$(Split-Path -Parent $PSScriptRoot)"
$perf = "$root\cpu-perf"
$src = "$root\driveclub-recomp"
$status = "$perf\runs\ship-check.txt"
$done = "$perf\runs\ship-check.done"
$python = 'C:\msys64\clang64\bin\python.exe'
Remove-Item $done, $status -ErrorAction SilentlyContinue
function Note([string] $text) { "$(Get-Date -Format HH:mm:ss) $text" | Out-File -Append -Encoding utf8 $status }
function Fail([string] $text) { Note "FAILED: $text"; Set-Content $done "failed: $text"; exit 1 }
$env:PATH = 'C:/msys64/clang64/bin;' + $env:PATH
try {
    $before = (Get-FileHash "$src\out\gpu\DriveClubGame.exe" -Algorithm SHA256).Hash
    Note "release rebuild (before $($before.Substring(0, 16)))"
    $p = Start-Process cmake -NoNewWindow -Wait -PassThru -ArgumentList @('--build', "$src/out/gpu", '--target', 'DriveClubGame', '--parallel', '6') `
        -RedirectStandardOutput "$perf\runs\ship-build.txt" -RedirectStandardError "$perf\runs\ship-build.err.txt"
    if ($p.ExitCode -ne 0) { Fail 'release build' }
    $steps = (Select-String -Path "$perf\runs\ship-build.txt" -Pattern '^\[\d+/(\d+)\]' | Select-Object -Last 1).Matches.Groups[1].Value
    $dst = "$perf\$Stage"
    New-Item -ItemType Directory -Force $dst | Out-Null
    Copy-Item "$src\out\gpu\DriveClubGame.exe" "$dst\DriveClubGame.exe" -Force
    $hash = (Get-FileHash "$dst\DriveClubGame.exe" -Algorithm SHA256).Hash
    Note "built $steps steps; staged $Stage $hash"
    if ($hash -eq $before) { Fail 'release executable unchanged: the new profile was not used' }

    $launcher = "$perf\pass8-launcher\DriveClubGame.exe"
    if (-not (Test-Path $launcher)) {
        New-Item -ItemType Directory -Force (Split-Path $launcher) | Out-Null
        Copy-Item "$root\play-ivy\runtime\DriveClubGame.exe" $launcher
    }
    Note "launcher copy $((Get-FileHash $launcher -Algorithm SHA256).Hash.Substring(0, 16))"

    Note 'smoke race'
    & $python "$perf\bench.py" "$Stage-smoke2" --exe "$dst\DriveClubGame.exe" --seconds 10 --thread-cpu *> "$perf\runs\$Stage-smoke2.console.txt"
    if ($LASTEXITCODE -ne 0) { Fail "smoke exit $LASTEXITCODE" }

    Note "comparison: $Rounds rounds"
    & "$perf\ab-exes.ps1" -Prefix ship -Names 'pass8;pass19;pass20' -Rounds $Rounds -Seconds 6 `
        -Exes "$launcher;$perf\pass19-defaults-release\DriveClubGame.exe;$dst\DriveClubGame.exe"
    Note "comparison failed runs: $((Get-Content "$perf\runs\ship-ab.done" -Raw).Trim())"
    Set-Content $done 'ok'
} catch {
    Fail "$_"
}
