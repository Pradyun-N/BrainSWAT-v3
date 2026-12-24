# Start (or -Remove) the unattended multi-day run as a Windows task. It restarts itself after a crash or when you sign in
# again after a reboot, and does nothing once every step is finished. Progress: results\long_run\status.txt
#   powershell -ExecutionPolicy Bypass -File scripts\start_long_run.ps1 [-Remove]
param([switch]$Remove)
$name = "BrainSWAT-LongRun"
$root = Split-Path -Parent $PSScriptRoot
if ($Remove) { Unregister-ScheduledTask -TaskName $name -Confirm:$false; "Removed $name"; return }
$action = New-ScheduledTaskAction -Execute (Join-Path $root ".venv\Scripts\pythonw.exe") -Argument "scripts\run_long.py" -WorkingDirectory $root
$logon = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$repeat = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 30) -RepetitionDuration (New-TimeSpan -Days 6)
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -WakeToRun -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $name -Action $action -Trigger @($logon, $repeat) -Settings $settings -Description "Brain SWAT long run (resumable)" -Force | Out-Null
Start-ScheduledTask -TaskName $name
"Started $name"
