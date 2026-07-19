import sitecustomize  # noqa: F401
import cv2
import numpy as np

# ========== PATHS ==========
video_path = "output_visible_watermark.avi"
logo_path = "ott_logo.png"
output_path = "decoded_pattern.txt"

# ========== LOAD VIDEO & LOGO ==========
cap = cv2.VideoCapture(video_path)
logo = cv2.imread(logo_path, cv2.IMREAD_COLOR)

if not cap.isOpened():
    print("❌ Cannot open video.")
    exit()
if logo is None:
    print("❌ Logo not found.")
    exit()

logo_h, logo_w = logo.shape[:2]
frame_idx = 0
positions = []

print("🔍 Starting logo detection...")

# ========== PROCESS FRAMES ==========
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Template matching
    res = cv2.matchTemplate(frame, logo, cv2.TM_CCOEFF_NORMED)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

    threshold = 0.7  # you can adjust this
    if max_val >= threshold:
        x, y = max_loc
        positions.append((frame_idx, x, y))
    else:
        positions.append((frame_idx, -1, -1))  # not detected

    frame_idx += 1

cap.release()

# ========== SAVE TO FILE ==========
with open(output_path, "w") as f:
    for frame_num, x, y in positions:
        f.write(f"{frame_num},{x},{y}\n")

print(f"✅ Detection complete! Pattern saved to {output_path}")
