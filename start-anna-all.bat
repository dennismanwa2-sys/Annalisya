@echo off
REM Starts BOTH the Anna screen app and the Cloudflare tunnel, each in its own
REM minimized window, from this file's own folder. Put a shortcut to this file
REM in your Startup folder (Win+R -> shell:startup) to launch everything
REM automatically when you log in. Runs as you, using your own .cloudflared
REM config (no Windows service, no admin, no system-folder permissions).
cd /d "%~dp0"
start "Anna Screen" /min cmd /k "npm run screen"
start "Cloudflare Tunnel" /min cmd /k "cloudflared tunnel run anna-screen"
