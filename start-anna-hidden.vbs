' start-anna-hidden.vbs — starts the Anna screen app AND the Cloudflare tunnel
' with NO visible windows. Runs as you, from this script's own folder, using
' your working .cloudflared config (no Windows service, no admin).
'
' Use it: double-click this file (nothing visibly happens — that's correct).
' Auto-start at login: put a shortcut to this file in your Startup folder
'   (Win+R -> shell:startup).
' To stop them later: open Task Manager and end "node.exe" and "cloudflared.exe".

Set fso = CreateObject("Scripting.FileSystemObject")
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)

Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = scriptDir

' The third argument (0) = hidden window; False = don't wait.
sh.Run "cmd /c npm run screen", 0, False
sh.Run "cmd /c cloudflared tunnel run anna-screen", 0, False
