# Windowed benchmark race with screenshots of the game window (fullscreen GDI captures come out black).
#   powershell -File cpu-perf/visual-capture.ps1 <label> [-Exe path] [-Set 'BB_A=1;BB_B=2'] [-Delay 10] [-Shots 3]
# Waits for the race to start (the benchmark's "racing" marker in game.log), then `Delay` seconds, then saves
# `Shots` PNGs two seconds apart as runs\<label>\shot<N>.png. Timings of these runs are not comparable (capture).
param(
    [Parameter(Mandatory = $true, Position = 0)] [string] $Label,
    [string] $Exe = "$(Split-Path -Parent $PSScriptRoot)\cpu-perf\pass13-ringdedup-release\DriveClubGame.exe",
    [string] $Set = '',
    [int] $Delay = 10,
    [int] $Shots = 3
)
$perf = Split-Path -Parent $PSCommandPath
$run = Join-Path $perf "runs\$Label"
$sets = @('--set', 'BB_FULLSCREEN=0')
foreach ($kv in ($Set -split ';' | Where-Object { $_ })) { $sets += '--set', $kv }
$bench = Start-Process 'C:\msys64\clang64\bin\python.exe' -PassThru -WindowStyle Minimized `
    -ArgumentList (@("`"$perf\bench.py`"", $Label, '--exe', "`"$Exe`"", '--seconds', '30') + $sets) `
    -RedirectStandardOutput "$perf\runs\$Label.console.txt"

Add-Type -AssemblyName System.Drawing
Add-Type @'
using System; using System.Runtime.InteropServices;
public static class Win {
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr dc, uint flags);
}
'@
$deadline = (Get-Date).AddMinutes(4)
while (-not (Test-Path "$run\game.log") -or -not (Select-String -Path "$run\game.log" -Pattern '^Benchmark: racing at' -Quiet)) {
    if ((Get-Date) -gt $deadline -or $bench.HasExited) { "no race start"; exit 1 }
    Start-Sleep -Milliseconds 500
}
Start-Sleep -Seconds $Delay
$game = Get-Process DriveClubGame -ErrorAction SilentlyContinue | Where-Object MainWindowHandle -ne 0 | Select-Object -First 1
if (-not $game) { "no game window"; exit 1 }
$h = $game.MainWindowHandle
[Win]::SetForegroundWindow($h) | Out-Null
Start-Sleep -Milliseconds 300
for ($i = 1; $i -le $Shots; $i++) {
    $r = New-Object Win+RECT
    [Win]::GetWindowRect($h, [ref]$r) | Out-Null
    $w = $r.R - $r.L; $hgt = $r.B - $r.T
    $bmp = New-Object System.Drawing.Bitmap $w, $hgt
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.CopyFromScreen($r.L, $r.T, 0, 0, $bmp.Size)
    $g.Dispose()
    $bmp.Save("$run\shot$i.png", [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    "shot $i ($w x $hgt)"
    Start-Sleep -Seconds 2
}
$bench.WaitForExit()
"bench exit: $($bench.ExitCode)"
