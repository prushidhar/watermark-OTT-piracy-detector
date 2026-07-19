import sitecustomize  # noqa: F401
import cv2
import numpy as np
import hashlib
import random

# === 1. User-Specific Identity ===
user_info = "Rushi | rushi@example.com | ID:abc123xyz"
user_hash = hashlib.sha256(user_info.encode()).hexdigest()
seed = int(user_hash, 16)

# === 2. Load Input Video and Logo ===
cap = cv2.VideoCapture("input_video.mp4")
if not cap.isOpened():
    print("❌ Cannot open video")
    exit()

logo = cv2.imread("ott_logo.png", cv2.IMREAD_UNCHANGED)  # Logo must be RGBA
if logo is None or len(logo.shape) < 3 or logo.shape[2] != 4:
    print("❌ Logo must be a transparent PNG with alpha channel")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter("output_subtle_watermark.avi", fourcc, fps, (width, height))

# === 3. Generate Slow Path with Only Few Jumps ===
rng = random.Random(seed)
num_key_positions = 4  # Only 4 changes over entire video
positions = [(rng.randint(0, width - logo.shape[1]), rng.randint(0, height - logo.shape[0]))
             for _ in range(num_key_positions)]

# Interpolate very slowly over entire frame count
smooth_path = []
for i in range(len(positions) - 1):
    start = np.array(positions[i])
    end = np.array(positions[i + 1])
    num_frames = frame_count // (num_key_positions - 1)
    for t in np.linspace(0, 1, num_frames):
        interp = (1 - t) * start + t * end
        smooth_path.append(tuple(interp.astype(int)))

while len(smooth_path) < frame_count:
    smooth_path.append(smooth_path[-1])

# === 4. Watermark Logo (Smooth + Subtle) ===
frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret or frame_idx >= len(smooth_path):
        break

    x, y = smooth_path[frame_idx]

    h, w = logo.shape[:2]
    if x + w > width or y + h > height:
        frame_idx += 1
        continue

    overlay = frame.copy()
    roi = overlay[y:y+h, x:x+w]

    logo_bgr = logo[:, :, :3]
    alpha_mask = logo[:, :, 3] / 255.0 * 0.25  # Only 25% visible

    for c in range(3):
        roi[:, :, c] = roi[:, :, c] * (1 - alpha_mask) + logo_bgr[:, :, c] * alpha_mask

    frame[y:y+h, x:x+w] = roi
    out.write(frame)
    frame_idx += 1

cap.release()
out.release()
print("✅ Subtle watermark video created: output_subtle_watermark.avi")
