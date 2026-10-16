@echo off
rem Measures how fast this laptop trains the spider brain (about 2 minutes).
cd /d "%~dp0.."
echo Installing what the simulator needs (first time only, can take a few minutes)...
python -m pip install --quiet --upgrade mujoco torch numpy
if errorlevel 1 (
  echo Could not install. Is Python installed? Try:  py -m pip install mujoco torch numpy
  pause
  exit /b 1
)
echo.
echo Measuring this laptop for 2 minutes. The fans may get loud, that is normal.
python -m scripts.train_spider --benchmark 120 --workers 0
echo.
echo Send Claude the line that starts with "This computer:".
pause
