# Sharing your OBS recordings with the clip machine (about 5 minutes; again whenever the recordings folder moves)

This is optional. Use it when OBS records on one Windows PC and the clip pipeline runs on another machine: every day the
pipeline's watcher copies your newest finished recording off the PC and turns it into Shorts drafts. If the recordings
are already on the machine that runs the pipeline, skip this and run `clip_job.py --source <file>` instead.

## What this does to the PC (and what it does not)

- It installs one small free program (rclone, the official version, checked against its published fingerprint before it
  is installed) and a Windows startup task.
- It shares ONE folder, the one OBS saves your recordings in, **read-only**, and only the `.mp4` and `.mkv` files in
  it. Nothing else on that drive is shared.
- Running it again with another folder **moves** the share: the old folder stops being shared and Windows takes back
  the read permission the first run added to it. The old folder and the recordings in it are not touched.
- Only the clip machine's Tailscale address can see it, and only on this PC's Tailscale address (such as
  `100.64.0.5`), never on your home or other networks. There is no password, no account and no remote
  control: nobody can change, delete or run anything on the PC.
- The PC never uploads a recording. The clip machine pulls it, and only after OBS has stopped writing it (it waits until
  the file has not changed for 15 minutes), so your live stream's upload is never taken.
- Your recordings stay where they are. Keep each one on the PC until it has been clipped.

## Before you start

- OBS: Settings, Output, Recording tab, "Recording Path" must be the folder you will share (for example
  `D:\Recordings\Streams`). The folder has to exist.
- Tailscale must be running on both machines.
- Know two addresses: this PC's Tailscale address (`-PcAddress`) and the clip machine's (`-AllowedAddress`). Both are
  shown in the Tailscale app or by `tailscale ip -4` on each machine.
- Use the Windows account you normally use (the one OBS runs in).
- Save `install-recording-share.ps1` from this folder into the PC's Downloads folder. If Downloads already has an older
  copy, Windows saves the new one as `install-recording-share (1).ps1`: delete the old one first, then save the new one
  again so the name is exactly `install-recording-share.ps1`.

## Steps

1. **Save the file** into the Downloads folder.
2. **Open PowerShell as administrator.** Right-click the Start button and choose "Terminal (Admin)" or "Windows
   PowerShell (Admin)", then click Yes.
3. **Paste this one line** with your two addresses and folder filled in, and press Enter. Wait up to a minute.

   ```
   powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\Downloads\install-recording-share.ps1" -RecordingsFolder "D:\Recordings\Streams" -PcAddress 100.64.0.5 -AllowedAddress 100.64.0.9
   ```

4. **Look for the green words `ALL DONE`.** Just below them it prints `Folder shared:` and the folder. Set
   `recordings.baseUrl` in the pipeline's `config.json` to `http://<PcAddress>:8788/`.

Which addresses `recordings.baseUrl` accepts: this machine (`localhost` or `127.0.0.1`), a Tailscale address (`100.64.x.x` to
`100.127.x.x`, or a Tailscale name ending in `.ts.net`) or a private home or office network address (`10.x.x.x`,
`172.16.x.x` to `172.31.x.x`, `192.168.x.x`, or a name ending in `.local`). A public internet address is refused, so a
recording never crosses the open internet. The setup script above always shares on a Tailscale address; if you serve the
folder yourself on your home network instead (any read-only WebDAV share, for example `rclone serve webdav`), point
`recordings.baseUrl` at that address and keep the share closed to every other device.

If you see red text instead: nothing is uploaded or changed on your recordings. Read the red text; it says what to fix.
If the red text came after the setup had already started the share (the last check), paste the removal line (below)
before anything else, so nothing half-installed stays running. Pasting the setup line a second time is also fine: it
stops the old share first. A yellow line that starts `STILL TO DO BY HAND` means the old folder is no longer shared but
Windows would not take back its read permission: right-click that folder, Properties, Security tab, and remove
`LOCAL SERVICE`.

Common causes of red text: Tailscale is not running on the PC (start it and paste again); the folder does not
exist yet, or its drive is not plugged in; Windows Firewall is switched off, or set to let incoming connections in, for
the network the address belongs to (the setup stops and says so: turn it back on in Windows Security, then paste
again); Windows Security removed the rclone program (give the folder `C:\ProgramData\RecordingShare` an exception).

Optional: if you use Tailscale, an access rule that only lets the clip machine reach `<PcAddress>:8788` is a second
lock on top of the Windows Firewall rule.

## Day to day

Nothing changes in OBS or when you stream, with one habit: **stop the recording when you are done; don't leave it paused
for long.** A recording paused for 15 minutes or more looks finished from outside, and the clip machine could copy half
a stream. A short pause is fine.

The watcher takes the newest recording it has not copied yet (the most recent stream) and waits for it to stop growing.
If you did not stream for a day, it picks up an older one it missed. The PC needs to be on, awake and signed in to Tailscale
while it copies. A 3-hour stream is 6 to 8 GB, so on a slow connection a copy can take hours. If the PC goes to
sleep in the middle, that is fine: the copy picks up where it stopped when the PC is awake again. If a new stream
starts while a copy is running, the copy pauses until the new recording is finished.

## To undo everything

Save `uninstall-recording-share.ps1` into Downloads the same way, open PowerShell as administrator, and paste this one
line:

```
powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\Downloads\uninstall-recording-share.ps1"
```

It removes the startup task, the program, the Windows Firewall rule and the read access on your folder. Your recordings
are not touched. It prints `ALL REMOVED` when it is finished.
