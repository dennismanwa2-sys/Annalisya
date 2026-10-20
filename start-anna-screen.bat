@echo off
REM Starts Anna's screen server from this file's own folder, so it works no
REM matter where the project lives. Double-click to run, or put a shortcut to
REM this file in your Startup folder to launch it automatically at login.
cd /d "%~dp0"
npm run screen
