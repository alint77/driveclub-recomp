param(
    [Parameter(Mandatory=$true)][string] $Label,
    [int] $Seconds = 25
)
$logical = [Environment]::ProcessorCount
$sw = [Diagnostics.Stopwatch]::StartNew()
$previous = @{}
$lastTime = 0
$rows = [System.Collections.Generic.List[object]]::new()
$raw = [System.Collections.Generic.List[object]]::new()
while ($sw.Elapsed.TotalSeconds -lt $Seconds) {
    $processes = @(Get-Process | Where-Object { $null -ne $_.CPU -and $_.Id -ne 0 })
    $now = $sw.Elapsed.TotalSeconds
    $window = $now - $lastTime
    $current = @{}
    foreach ($process in $processes) {
        $current[$process.Id] = [double]$process.CPU
    }
    if ($previous.Count -gt 0) {
        $cost = [ordered]@{
            desktop = 0.0
            codex = 0.0
            codex_helpers = 0.0
            dwm = 0.0
            game = 0.0
            installer = 0.0
            total = 0.0
        }
        foreach ($process in $processes) {
            if (!$previous.ContainsKey($process.Id)) { continue }
            $used = [Math]::Max(0.0, ($current[$process.Id] - $previous[$process.Id]) / $window)
            $cost.total += $used
            switch -Regex ($process.ProcessName) {
                '^ChatGPT$' { $cost.desktop += $used; break }
                '^codex$' { $cost.codex += $used; break }
                '^(codex-.+|node_repl|node)$' { $cost.codex_helpers += $used; break }
                '^dwm$' { $cost.dwm += $used; break }
                '^DriveClubGame' { $cost.game += $used; break }
                '^(winget|AppInstaller|msiexec)' { $cost.installer += $used; break }
            }
            if ($used -gt 0) {
                $raw.Add([pscustomobject]@{
                    elapsed_sec = [Math]::Round($now, 3)
                    pid = $process.Id
                    process = $process.ProcessName
                    logical_cores = [Math]::Round($used, 4)
                })
            }
        }
        $row = [ordered]@{ elapsed_sec = [Math]::Round($now, 3); interval_sec = [Math]::Round($window, 3) }
        foreach ($group in $cost.Keys) {
            $row[$group] = [Math]::Round($cost[$group], 4)
        }
        $rows.Add([pscustomobject]$row)
    }
    $previous = $current
    $lastTime = $now
    Start-Sleep -Milliseconds 950
}
$rows | Export-Csv -LiteralPath (Join-Path $PSScriptRoot "$Label-cpu.csv") -NoTypeInformation
$raw | Export-Csv -LiteralPath (Join-Path $PSScriptRoot "$Label-processes.csv") -NoTypeInformation
$weight = ($rows | Measure-Object interval_sec -Sum).Sum
foreach ($group in 'desktop','codex','codex_helpers','dwm','game','installer','total') {
    $mean = ($rows | ForEach-Object { $_.$group * $_.interval_sec } | Measure-Object -Sum).Sum / $weight
    $peak = ($rows | Measure-Object $group -Maximum).Maximum
    '{0,-15} mean {1,5:N2} logical cores ({2,5:N2}% of host), peak {3,5:N2} cores' -f $group,$mean,($mean * 100 / $logical),$peak
}

