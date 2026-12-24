# Remove the recording share. PASTE THIS WHOLE BLOCK INTO AN *ADMINISTRATOR* POWERSHELL WINDOW.
# Removes: the startup task, the running share, the firewall rule, the read access given on the recordings folder, and
# C:\ProgramData\RecordingShare. Your recordings are NOT touched. Safe to run twice.

$ErrorActionPreference = 'Continue'   # keep going: remove as much as possible even if one step is already gone
$InstallDir = Join-Path $env:ProgramData 'RecordingShare'
$TaskName = 'RecordingShare'
$RuleName = 'Recording Share (one machine only)'

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
if (-not ([Security.Principal.WindowsPrincipal]$identity).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'This PowerShell is not running as Administrator. Close it, right-click PowerShell, choose "Run as administrator", and paste again.'
}

# 1. Stop and remove the startup task (this also stops the share's launcher)
Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue

# 2. Stop the share itself. First any launcher still running without its task (it would start the share again 20 seconds
#    after we stop it), then only the copy of rclone that lives in our folder.
Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -like '*serve-recordings.ps1*' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
$ours = Join-Path $InstallDir 'bin\rclone.exe'
Get-Process -Name rclone -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $ours } | Stop-Process -Force -ErrorAction SilentlyContinue

# 3. Firewall rule
Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule

# 4. Take back the read access that was given on the recordings folder
$aclLeft = $null
$note = Join-Path $InstallDir 'folder.txt'
if (Test-Path -LiteralPath $note) {
    $folder = (Get-Content -LiteralPath $note -Raw).Trim()
    if ($folder -and (Test-Path -LiteralPath $folder -PathType Container)) {
        icacls $folder /remove '*S-1-5-19' | Out-Null
        if ($LASTEXITCODE -eq 0) { Write-Host "Read access removed from: $folder" }
        else { $aclLeft = "the read access for LOCAL SERVICE on $folder (remove it by hand: folder Properties, Security tab)" }
    }
    elseif ($folder) {
        # A folder on a disk that is unplugged keeps its permissions: nothing is shared any more, but say so.
        Write-Host "The folder $folder was not found (a disk that is not plugged in?). If it comes back, check its Security tab for LOCAL SERVICE."
    }
}
else {
    Write-Host 'No folder note found: if you moved things by hand, check the recordings folder Security tab for LOCAL SERVICE.'
}

# 5. Program files, launcher and log
Start-Sleep -Seconds 2
Remove-Item -LiteralPath $InstallDir -Recurse -Force -ErrorAction SilentlyContinue

$left = @()
if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) { $left += 'the startup task' }
if (Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue) { $left += 'the firewall rule' }
if ($aclLeft) { $left += $aclLeft }
if (Test-Path -LiteralPath $InstallDir) { $left += "the folder $InstallDir (restart Windows, then delete it)" }
if ($left.Count -eq 0) { Write-Host 'ALL REMOVED. Your recordings were not touched.' -ForegroundColor Green }
else { Write-Host ('NOT FULLY REMOVED: ' + ($left -join ', ') + '. Say so.') -ForegroundColor Yellow }
