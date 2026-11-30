# Builds the profiling build, then runs one benchmark with the given settings. Always writes runs\<label>.done:
# "build failed <code>" or the benchmark's exit code.
#   powershell -File cpu-perf/build-and-run.ps1 <label> [-Set 'BB_A=1;BB_B=2'] [-Seconds 20] [-Dir gpu-profile]
param(
    [Parameter(Mandatory = $true, Position = 0)] [string] $Label,
    [string] $Set = '',
    [int] $Seconds = 20,
    [string] $Dir = 'gpu-profile'
)
$perf = Split-Path -Parent $PSCommandPath
$done = Join-Path $perf "runs\$Label.done"
Remove-Item $done -ErrorAction SilentlyContinue
try {
    $env:PATH = 'C:/msys64/clang64/bin;' + $env:PATH
    $build = Start-Process cmake -NoNewWindow -Wait -PassThru `
        -ArgumentList @('--build', "$(Split-Path -Parent $PSScriptRoot)/driveclub-recomp/out/$Dir", '--target', 'DriveClubGame', '--parallel', '6') `
        -RedirectStandardOutput (Join-Path $perf "runs\$Label.build.txt") -RedirectStandardError (Join-Path $perf "runs\$Label.build.err.txt")
    if ($build.ExitCode -ne 0) { Set-Content $done "build failed $($build.ExitCode)"; exit 1 }
    $exe = "$(Split-Path -Parent $PSScriptRoot)\driveclub-recomp\out\$Dir\DriveClubGame.exe"
    $benchArgs = @("$perf\bench.py", $Label, '--exe', $exe, '--seconds', "$Seconds")
    foreach ($kv in ($Set -split ';' | Where-Object { $_ })) { $benchArgs += '--set', $kv }
    & 'C:\msys64\clang64\bin\python.exe' @benchArgs *> (Join-Path $perf "runs\$Label.console.txt")
    Set-Content $done "$LASTEXITCODE"
} catch {
    Set-Content $done "error: $_"
}
