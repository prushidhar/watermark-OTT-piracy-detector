@echo off
echo Creating demo watermarked video and running detection...
echo.
cd /d "%~dp0"
python decode_watermark.py
if errorlevel 1 goto :error
python ultimate_detector.py --video output_visible_watermark.avi --logo ott_logo.png --users user_database.csv --output-dir reports --frame-skip 5 --max-frames 60 --preview-limit 3
if errorlevel 1 goto :error
echo.
echo Demo complete. Open the latest JSON report in the reports folder.
goto :done
:error
echo.
echo Demo failed. Check that input_video.mp4 and ott_logo.png exist.
:done
echo.
pause >nul
