# Share your OBS recordings folder (read-only) with the machine that clips them, over Tailscale only. RUN IT FROM AN *ADMINISTRATOR* POWERSHELL WINDOW (opened from YOUR Windows account):
#   powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\Downloads\install-recording-share.ps1"
# Without -RecordingsFolder it shares Videos\Streams, as before. To share another folder, name it:
#   powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\Downloads\install-recording-share.ps1" -RecordingsFolder "D:\Recordings\Streams"
# Run it again with a new folder to move the share: the old folder stops being shared and loses the read access this tool
# gave it. Undo everything with uninstall-recording-share.ps1.

# What it sets up (nothing else is changed):
#   * rclone (pinned release, checked against its published SHA-256) in C:\ProgramData\RecordingShare
#   * a startup task that shares ONE folder (your Videos\Streams folder unless you name another), read-only, as the low-privilege
#     account LOCAL SERVICE:
#       - only on this PC's Tailscale address (-PcAddress, not on your other networks),
#       - only *.mp4 and *.mkv files are visible,
#       - no logins, no passwords, no remote commands, no way to change or delete a file
#   * a Windows Firewall rule that lets in only the clip machine's address (-AllowedAddress) on one port
#   * read access for LOCAL SERVICE on that one folder (the uninstall removes it)
# Your recordings are never copied by this PC and never touched: the clip machine pulls a recording only after OBS
# has stopped writing it.

[CmdletBinding()]
param(
    # The one folder to share. Optional: left out, it is Videos\Streams in the account that opened this window.
    [Alias('Folder')]
    [string]$RecordingsFolder,

    # This PC's own Tailscale address (100.64.0.0 to 100.127.255.255): the share is reachable only there.
    [Parameter(Mandatory)] [ValidatePattern('^100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])(\.\d{1,3}){2}$')] [string]$PcAddress,

    # The one machine allowed to read the share: the machine that runs the clip pipeline.
    [Parameter(Mandatory)] [ValidatePattern('^100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])(\.\d{1,3}){2}$')] [string]$AllowedAddress
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

# ---- 1. The folder: the one named with -RecordingsFolder, else Videos\Streams in the account that opened this window ----
# Resolved here, in your own session, and written into the startup task as a fixed path. (The startup task itself runs
# as another account, which would find a different Videos folder.) Windows knows where Videos really is, also when it
# was moved or sits in OneDrive. OBS must save its recordings into this folder (Settings > Output > Recording).
function ConvertTo-ShareFolderText {
    # Tidies the text typed after -RecordingsFolder. Only ever called for a named folder; it keeps spaces and & as they are.
    param([string]$Text)
    $quoteChars = [char[]]@(34, 39, 0x201C, 0x201D, 0x2018, 0x2019)   # plain and curly quotes a paste can leave around the path
    $clean = $Text.Trim().Trim($quoteChars).Trim().TrimEnd('\', '/')   # and a closing slash
    if (-not $clean) { throw 'The folder name after -RecordingsFolder is empty. Put the full folder path in quotes, for example "D:\Recordings\Streams".' }
    if ($clean -match '^[A-Za-z]:$') { throw "That is a whole drive, too broad to share ($clean). Pick the folder that holds only the OBS recordings." }
    if ($clean -notmatch '^[A-Za-z]:[\\/]') { throw "The folder must be written in full, starting with its drive letter, like D:\Recordings\Streams (got: $clean)." }
    if (($clean.IndexOfAny([IO.Path]::GetInvalidPathChars()) -ge 0) -or ($clean.IndexOfAny([char[]]'*?<>|"') -ge 0)) {
        throw "The folder name has a character Windows does not allow in a path ($clean)."
    }
    return $clean
}
$VideosFolder = [Environment]::GetFolderPath('MyVideos')
$FolderNamed = $PSBoundParameters.ContainsKey('RecordingsFolder')   # a named but empty folder is an error below, never a quiet fall back to Videos
if ($FolderNamed) { $RecordingsFolder = ConvertTo-ShareFolderText $RecordingsFolder }
else { $RecordingsFolder = if ($VideosFolder) { Join-Path $VideosFolder 'Streams' } else { '' } }

# ---- Fixed settings (checked by whoever runs the clip machine; do not edit) -----------------------------------------------------
$Port = 8788
$RcloneVersion = 'v1.76.1'
$RcloneZipName = "rclone-$RcloneVersion-windows-amd64.zip"
$RcloneUrl = "https://downloads.rclone.org/$RcloneVersion/$RcloneZipName"
$RcloneSha256 = 'dd427474e0cdb8bf1461c742340c893f153ec7bede92e5c1c80659248ec1dfa8'   # from https://downloads.rclone.org/v1.76.1/SHA256SUMS
$InstallDir = Join-Path $env:ProgramData 'RecordingShare'
$TaskName = 'RecordingShare'
$RuleName = 'Recording Share (one machine only)'
$SidSystem = '*S-1-5-18'; $SidAdmins = '*S-1-5-32-544'; $SidLocalService = '*S-1-5-19'

# ---- 2. Checks before anything is changed ----------------------------------------------------------------
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
if (-not ([Security.Principal.WindowsPrincipal]$identity).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'This PowerShell is not running as Administrator. Close it, right-click PowerShell, choose "Run as administrator", and paste again.'
}
if (-not $RecordingsFolder) { throw 'Windows did not say where your Videos folder is. Say so.' }
if (-not (Test-Path -LiteralPath $RecordingsFolder -PathType Container)) {
    throw "The folder $RecordingsFolder does not exist. Make a folder called Streams inside your Videos folder, set OBS (Settings, Output, Recording Path) to it, then paste again."
}
Write-Host "Windows account: $env:USERNAME. Folder to share: $RecordingsFolder"
if ($RecordingsFolder -match 'OneDrive') {
    Write-Warning 'Your Videos folder is inside OneDrive. OneDrive may upload recordings while you stream. Say so; it is not changed here.'
}
$Folder = (Resolve-Path -LiteralPath $RecordingsFolder).ProviderPath.TrimEnd('\')
# LOCAL SERVICE cannot see a network drive that belongs to this login, nor a UNC path: refuse those instead of sharing nothing.
$driveRoot = [IO.Path]::GetPathRoot($Folder)
$driveInfo = if ($driveRoot -match '^[A-Za-z]:\\$') { New-Object IO.DriveInfo $driveRoot } else { $null }
if ((-not $driveInfo) -or ($driveInfo.DriveType -eq 'Network')) {
    throw "The folder $Folder is on a network location. The share runs as another Windows account that cannot use it. Pick a folder on a disk inside this PC."
}
# A disk formatted FAT or exFAT has no file permissions to set, so there is nothing to grant (and icacls would fail on it).
$FolderHasAcls = $driveInfo.DriveFormat -in @('NTFS', 'ReFS')
$tooBroad = @($env:SystemRoot, $env:ProgramFiles, ${env:ProgramFiles(x86)}, $env:ProgramData, $env:USERPROFILE, (Split-Path $env:USERPROFILE -Parent)) | Where-Object { $_ }
if (($Folder -match '^[A-Za-z]:$') -or ($tooBroad -contains $Folder)) {
    throw "That folder is too broad to share ($Folder). Pick the folder that holds only the OBS recordings."
}
if (-not (Get-NetIPAddress -IPAddress $PcAddress -ErrorAction SilentlyContinue)) {
    throw "Tailscale is not running on this PC (no $PcAddress address). Start Tailscale, then paste again."
}
# The firewall rule below is the only thing that keeps other devices on the Tailscale network out (the share has no
# password). So the Windows Firewall profile that covers the Tailscale network must be on and must block inbound by default.
$tsAdapter = (Get-NetIPAddress -IPAddress $PcAddress -ErrorAction SilentlyContinue | Select-Object -First 1).InterfaceAlias
$tsCategory = if ($tsAdapter) { [string](Get-NetConnectionProfile -InterfaceAlias $tsAdapter -ErrorAction SilentlyContinue | Select-Object -First 1).NetworkCategory } else { '' }
$fwProfileNames = switch ($tsCategory) {
    'Public' { @('Public') }
    'Private' { @('Private') }
    'DomainAuthenticated' { @('Domain') }
    default { @('Domain', 'Private', 'Public') }   # could not tell which one covers Tailscale: all three must be safe
}
foreach ($fwProfile in (Get-NetFirewallProfile -Name $fwProfileNames)) {
    if ([string]$fwProfile.Enabled -ne 'True') {
        throw "Windows Defender Firewall is turned off for the $($fwProfile.Name) network profile, which covers Tailscale. Turn it on (Windows Security, Firewall and network protection), then paste again. Nothing was installed."
    }
    if ([string]$fwProfile.DefaultInboundAction -eq 'Allow') {
        throw "Windows Defender Firewall lets incoming connections in by default on the $($fwProfile.Name) network profile, which covers Tailscale. Set it back to block (Windows Security, Firewall and network protection), then paste again. Nothing was installed."
    }
}

# ---- 2b. Moving the share: stop sharing the old folder first ------------------------------------------------
# folder.txt (written by an earlier install) names the folder that was shared. When this run shares a different one, the
# old share is retired right here, before the download and before anything new is set up, so that nothing can leave it
# shared if a later step fails: the startup task and its launcher (which would bring the old share back at the next
# start), the running share, the firewall rule, and the read access this tool gave LOCAL SERVICE on the old folder.
# The old folder and its recordings are not touched. The same folder again is an ordinary reinstall (nothing retired).
$FolderNote = Join-Path $InstallDir 'folder.txt'
$OldFolder = if (Test-Path -LiteralPath $FolderNote) { ([string](Get-Content -LiteralPath $FolderNote -Raw -ErrorAction SilentlyContinue)).Trim().TrimEnd('\') } else { '' }
$OldAccessLeft = $null
if ($OldFolder -and ($OldFolder -ne $Folder)) {   # -ne ignores upper/lower case, like Windows paths
    Write-Host "The share used to be on $OldFolder. Stopping that share and taking its read access back."
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -like '*serve-recordings.ps1*' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    $oldRclone = Join-Path $InstallDir 'bin\rclone.exe'
    Get-Process -Name rclone -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $oldRclone } | Stop-Process -Force -ErrorAction SilentlyContinue
    Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    Remove-Item -LiteralPath (Join-Path $InstallDir 'serve-recordings.ps1') -Force -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $OldFolder -PathType Container) {
        icacls $OldFolder /remove $SidLocalService | Out-Null
        if ($LASTEXITCODE -ne 0) { $OldAccessLeft = $OldFolder }
    }
    if ($OldAccessLeft) {
        Write-Warning "The old folder is no longer shared, but its read access for LOCAL SERVICE could not be removed: $OldAccessLeft (remove it by hand: folder Properties, Security tab, LOCAL SERVICE)."
    }
    else { Write-Host "Old folder retired: $OldFolder" }
}

# ---- 3. Download rclone and check its published checksum -----------------------------------------------
$Work = Join-Path ([IO.Path]::GetTempPath()) ('recording-share-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $Work | Out-Null
try {
    $zip = Join-Path $Work $RcloneZipName
    Invoke-WebRequest -UseBasicParsing -Uri $RcloneUrl -OutFile $zip
    $actual = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $RcloneSha256) { throw "The rclone download does not match its published checksum (got $actual). Nothing was installed." }
    Expand-Archive -LiteralPath $zip -DestinationPath $Work
    $exe = Get-ChildItem -Path $Work -Recurse -Filter rclone.exe | Select-Object -First 1
    if (-not $exe) { throw 'rclone.exe was not in the download.' }

    # ---- 4. Install folder: only administrators can change it; LOCAL SERVICE can read it and write the log ----
    # Pasting this block again (a reinstall) must work: Windows won't overwrite rclone.exe while it runs, so the old task,
    # its launcher (which would start rclone again) and the old share are stopped first.
    $rcloneTarget = Join-Path $InstallDir 'bin\rclone.exe'
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -like '*serve-recordings.ps1*' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Get-Process -Name rclone -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $rcloneTarget } | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
    New-Item -ItemType Directory -Force -Path (Join-Path $InstallDir 'bin'), (Join-Path $InstallDir 'logs') | Out-Null
    Copy-Item -LiteralPath $exe.FullName -Destination $rcloneTarget -Force
    Set-Content -LiteralPath (Join-Path $InstallDir 'folder.txt') -Value $Folder -Encoding UTF8   # so the uninstall knows which folder to un-share
    icacls $InstallDir /inheritance:r /grant:r "${SidSystem}:(OI)(CI)F" "${SidAdmins}:(OI)(CI)F" "${SidLocalService}:(OI)(CI)RX" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Could not lock down the install folder.' }
    icacls (Join-Path $InstallDir 'logs') /grant "${SidLocalService}:(OI)(CI)M" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Could not allow the log folder.' }

    # ---- 5. The launcher the startup task runs (waits for Tailscale, restarts the share if it stops) --------
    $launcher = @'
# Started at Windows startup by the task RecordingShare (account LOCAL SERVICE). Shares one folder, read-only.
$ErrorActionPreference = 'Continue'
$ip = '__IP__'
$port = __PORT__
$folder = '__FOLDER__'
$dir = '__DIR__'
$rclone = Join-Path $dir 'bin\rclone.exe'
$argText = 'serve webdav "' + $folder + '" --addr ' + $ip + ':' + $port + ' --read-only --dir-cache-time 5s --ignore-case --include "/*.mp4" --include "/*.mkv" --server-read-timeout 12h --server-write-timeout 12h --config "' + (Join-Path $dir 'rclone.conf') + '" --cache-dir "' + (Join-Path $dir 'logs') + '" --log-level NOTICE --log-file "' + (Join-Path $dir 'logs\rclone.log') + '"'
while ($true) {
    if (Get-NetIPAddress -IPAddress $ip -ErrorAction SilentlyContinue) {
        $p = $null   # a failed start (for example the antivirus holds rclone.exe for a moment) must not reuse the last process
        try { $p = Start-Process -FilePath $rclone -ArgumentList $argText -PassThru -WindowStyle Hidden -ErrorAction Stop }
        catch { $p = $null }
        if ($p) {
            while (-not $p.HasExited) {
                Start-Sleep -Seconds 30
                if (-not (Get-NetIPAddress -IPAddress $ip -ErrorAction SilentlyContinue)) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; break }
            }
        }
    }
    Start-Sleep -Seconds 20   # also the pause before the next try to start the share
}
'@
    $launcher = $launcher.Replace('__IP__', $PcAddress).Replace('__PORT__', [string]$Port).Replace('__DIR__', $InstallDir.Replace("'", "''")).Replace('__FOLDER__', $Folder.Replace("'", "''"))   # the folder last: its own text is never searched for placeholders
    Set-Content -LiteralPath (Join-Path $InstallDir 'serve-recordings.ps1') -Value $launcher -Encoding UTF8

    # ---- 6. Let LOCAL SERVICE read (only read) the recordings folder ---------------------------------------------
    if ($FolderHasAcls) {
        icacls $Folder /grant "${SidLocalService}:(OI)(CI)RX" | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Could not give read access to $Folder" }
    }
    else { Write-Host "The disk of $Folder (format: $($driveInfo.DriveFormat)) has no file permissions, so there is no read access to set; the share can read it as it is." }

    # ---- 7. Firewall: only the clip machine's Tailscale address, only this program, only this port ---------------------------
    Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    New-NetFirewallRule -DisplayName $RuleName -Direction Inbound -Action Allow -Protocol TCP -LocalAddress $PcAddress -LocalPort $Port `
        -RemoteAddress $AllowedAddress -Program (Join-Path $InstallDir 'bin\rclone.exe') -Profile Any | Out-Null

    # ---- 8. Start with Windows, as LOCAL SERVICE (no account or password for you to manage) --------------------
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    $action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument ('-NoProfile -ExecutionPolicy Bypass -File "' + (Join-Path $InstallDir 'serve-recordings.ps1') + '"')
    $trigger = New-ScheduledTaskTrigger -AtStartup
    $principal = New-ScheduledTaskPrincipal -UserId 'NT AUTHORITY\LOCAL SERVICE' -LogonType ServiceAccount -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew `
        -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings `
        -Description 'Read-only share of the OBS recordings folder for one machine' | Out-Null
    Start-ScheduledTask -TaskName $TaskName

    # ---- 9. Check it listens on the Tailscale address and nowhere else ----------------------------------------------
    $listening = @()
    for ($i = 0; $i -lt 20 -and $listening.Count -eq 0; $i++) {
        Start-Sleep -Seconds 2
        $listening = @(Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)
    }
    if ($listening.Count -eq 0) { throw "The share did not start. Look at $InstallDir\logs\rclone.log and say so. To undo the install, paste uninstall-recording-share.ps1." }
    $addresses = @($listening | Select-Object -ExpandProperty LocalAddress -Unique)
    if ($addresses.Count -ne 1 -or $addresses[0] -ne $PcAddress) {
        throw ("Port $Port is open on " + ($addresses -join ', ') + ", not only on the Tailscale address $PcAddress. Paste uninstall-recording-share.ps1 now and say so.")
    }
    Write-Host ''
    Write-Host "ALL DONE. The recordings folder is shared read-only on $($addresses[0]) port $Port (the clip machine only)." -ForegroundColor Green
    Write-Host "Folder shared: $Folder"
    if ($OldAccessLeft) { Write-Host "STILL TO DO BY HAND: remove LOCAL SERVICE from the Security tab of $OldAccessLeft (the old folder is not shared any more)." -ForegroundColor Yellow }
    Write-Host 'Say so it is done. To remove everything later, paste uninstall-recording-share.ps1 the same way.'
}
finally {
    Remove-Item -LiteralPath $Work -Recurse -Force -ErrorAction SilentlyContinue
}
