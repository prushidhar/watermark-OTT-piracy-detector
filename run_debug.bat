@echo off
echo Starting Detection Debug Tool...
echo.
cd /d "%~dp0"
python debug_detector.py
echo.
echo Press any key to exit...
pause >nul