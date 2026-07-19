@echo off
echo Running ultimate watermark scan on watermarked demo video...
echo.
cd /d "%~dp0"
python ultimate_detector.py --video output_visible_watermark.avi --logo ott_logo.png --users user_database.csv --output-dir reports --frame-skip 5 --min-confidence 0.45 --preview-limit 5
echo.
echo Press any key to exit...
pause >nul
