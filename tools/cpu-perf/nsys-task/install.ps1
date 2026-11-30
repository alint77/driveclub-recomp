# One-time setup (run elevated): installs the Nsight Systems capture task, so captures can then be started
# without a UAC prompt (cpu-perf\nsys-capture.ps1). Copies runner.ps1 to C:\ProgramData\DriveclubNsys with
# write access for administrators and SYSTEM only, and registers "DriveclubNsysCapture": on demand, as the
# current user on the interactive desktop (the game window shows), with highest privileges.
# Uninstall: Unregister-ScheduledTask DriveclubNsysCapture -Confirm:$false; Remove-Item C:\ProgramData\DriveclubNsys -Recurse
param([Parameter(Mandatory = $true)] [string] $User)
$ErrorActionPreference = 'Stop'
$dir = 'C:\ProgramData\DriveclubNsys'
New-Item -ItemType Directory -Force $dir | Out-Null
Copy-Item (Join-Path $PSScriptRoot 'runner.ps1') (Join-Path $dir 'runner.ps1') -Force
# Well-known SIDs: Administrators, SYSTEM, Users (read and execute only).
icacls $dir /inheritance:r /grant:r '*S-1-5-32-544:(OI)(CI)F' '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-545:(OI)(CI)RX' | Out-Null
$action = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Minimized -File `"$dir\runner.ps1`""
$principal = New-ScheduledTaskPrincipal -UserId $User -LogonType Interactive -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName 'DriveclubNsysCapture' -Action $action -Principal $principal `
    -Settings $settings -Force | Out-Null
"installed: task DriveclubNsysCapture -> $dir\runner.ps1 (user $User)"
