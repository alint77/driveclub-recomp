# Builds the release build (out\gpu), stages it as <Pass>-release\DriveClubGame.exe (hash in the status file) and runs
# the same-binary A/B of one switch (ab-pairs.ps1). Progress in runs\<Pass>-chain.txt; runs\<Pass>-chain.done holds the
# outcome ("ok" or what failed).
#   release-ab.ps1 -Pass pass17-texset -Switch BB_TEXSET_REVALIDATE [-Off 0] [-On 1] [-Pairs 2] [-Seconds 10] [-Base 'BB_X=1']
param(
    [Parameter(Mandatory = $true)] [string] $Pass,
    [Parameter(Mandatory = $true)] [string] $Switch,
    [string] $Off = '0',
    [string] $On = '1',
    [int] $Pairs = 2,
    [int] $Seconds = 6,
    [string] $Base = ''
)
$perf = Split-Path -Parent $PSCommandPath
$status = "$perf\runs\$Pass-chain.txt"
$done = "$perf\runs\$Pass-chain.done"
Remove-Item $done, $status -ErrorAction SilentlyContinue
function Note([string] $text) { "$(Get-Date -Format HH:mm:ss) $text" | Out-File -Append -Encoding utf8 $status }
try {
    Note 'building release'
    $env:PATH = 'C:/msys64/clang64/bin;' + $env:PATH
    $build = Start-Process cmake -NoNewWindow -Wait -PassThru `
        -ArgumentList @('--build', "$(Split-Path -Parent $PSScriptRoot)/driveclub-recomp/out/gpu", '--target', 'DriveClubGame', '--parallel', '6') `
        -RedirectStandardOutput "$perf\runs\$Pass.build.txt" -RedirectStandardError "$perf\runs\$Pass.build.err.txt"
    if ($build.ExitCode -ne 0) { Note "build failed $($build.ExitCode)"; Set-Content $done 'build failed'; exit 1 }
    $dst = "$perf\$Pass-release"
    New-Item -ItemType Directory -Force $dst | Out-Null
    Copy-Item "$(Split-Path -Parent $PSScriptRoot)\driveclub-recomp\out\gpu\DriveClubGame.exe" "$dst\DriveClubGame.exe" -Force
    Note "staged $((Get-FileHash "$dst\DriveClubGame.exe" -Algorithm SHA256).Hash)"
    Note 'A/B'
    & "$perf\ab-pairs.ps1" -Prefix $Pass -Switch $Switch -Off $Off -On $On -Exe "$dst\DriveClubGame.exe" `
        -Pairs $Pairs -Seconds $Seconds -Base $Base
    Note "A/B failed runs: $((Get-Content "$perf\runs\$Pass-ab.done" -Raw).Trim())"
    Set-Content $done 'ok'
} catch {
    Note "error: $_"
    Set-Content $done "error: $_"
}
