@echo off
rem Trains the spider brain overnight on this laptop and restarts itself if anything crashes.
rem Usage: double-click (8 hours), or run:  train_overnight.bat 6   (for 6 hours)
rem Keep the laptop PLUGGED IN, lid open, on a hard surface (not a bed). Close this window to stop.
cd /d "%~dp0.."
set HOURS=%1
if "%HOURS%"=="" set HOURS=8
python -m pip install --quiet mujoco torch numpy
if not exist runs\spider8_laptop\brain.pt if exist hardware\spider\spider8_brain.pt (
  mkdir runs\spider8_laptop 2>nul
  copy hardware\spider\spider8_brain.pt runs\spider8_laptop\brain.pt >nul
  echo Starting from the brain trained in the cloud.
)
:again
python -m scripts.train_spider --total-hours %HOURS% --workers 0 --resume --run runs\spider8_laptop
if errorlevel 1 (
  echo Training stopped unexpectedly. Restarting in 10 seconds from the last save...
  timeout /t 10 >nul
  goto again
)
echo Finished %HOURS% hours of training. The brain is in runs\spider8_laptop\brain.pt
pause
