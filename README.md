# OTT Watermark Anti-Piracy Toolkit

This project detects visible or logo-based watermarks in video, optionally extracts nearby user text with OCR, and produces evidence reports that can help trace leaked OTT content back to an account.

## What Is Included

- `gui_detector_.py` - the main Tkinter GUI for interactive watermark and user detection.
- `ultimate_detector.py` - repeatable command-line scanner for JSON/CSV evidence reports.
- `debug_detector.py` - file-quality and detector diagnostics for a logo/video pair.
- `sample_users.csv` - example database with `UserID`, `Name`, and `Email`.
- `test_*.py` - smoke and regression checks for the detector components.

## Setup

Install Python dependencies:

```powershell
pip install -r requirements.txt
```

For best user identification, install Tesseract OCR:

- Windows installer: https://github.com/UB-Mannheim/tesseract/wiki
- Recommended install path: `C:\Program Files\Tesseract-OCR\`

Check your setup:

```powershell
python setup_helper.py
```

## Run The GUI

```powershell
python gui_detector_.py
```

Or double-click:

```text
run_detector.bat
```

In the GUI:

1. Load a CSV user database.
2. Load the logo or watermark image.
3. Load the video.
4. Run the detector and review the live results.

## Run The Ultimate Scanner

The CLI is the best path for repeatable scans and shareable evidence.

```powershell
python ultimate_detector.py --video input_video.mp4 --logo ott_logo.png --users sample_users.csv
```

Useful options:

```powershell
python ultimate_detector.py `
  --video input_video.mp4 `
  --logo ott_logo.png `
  --users sample_users.csv `
  --output-dir reports `
  --frame-skip 5 `
  --min-confidence 0.45 `
  --preview-limit 5
```

Outputs:

- JSON report with metadata, settings, detections, suspected users, and preview paths.
- CSV report for spreadsheet review.
- Annotated preview images for the first detections.

The CLI accepts user CSV columns in either canonical or common lowercase formats, such as:

```csv
UserID,Name,Email
U001,John Smith,john.smith@example.com
```

or:

```csv
name,email,user_id
John Smith,john.smith@example.com,U001
```

## Diagnostics

Run the debug tool with the bundled defaults:

```powershell
python debug_detector.py
```

Press Enter for both prompts to use:

- `ott_logo.png`
- `input_video.mp4`

The tool checks logo quality, video readability, template matching, edge detection, and ORB feature matching.

## Tests

Run all checks:

```powershell
python -m compileall .
python test_detector.py
python test_enhancements.py
python test_ultimate_detector.py
```

## Practical Tips

- Use a clear logo template that closely matches the watermark in the video.
- Increase `--frame-skip` for faster scans; decrease it for stronger coverage.
- Raise `--min-confidence` to reduce false positives; lower it if the watermark is faint.
- Keep OCR-based user evidence separate from logo-only detections when reviewing reports.
- Pattern-only user matching is disabled by default in `ultimate_detector.py` to avoid weak accusations. Use `--allow-pattern-user-match` only when you understand that tradeoff.

## Legal Notice

Use this toolkit only for legitimate anti-piracy, content protection, and forensic workflows where you have the right to inspect the media and user data. Handle user information according to applicable privacy laws and organizational policy.
