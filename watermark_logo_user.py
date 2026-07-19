import sitecustomize  # noqa: F401
import cv2
import numpy as np
import hashlib
import random

# === 1. User Info for Unique Pattern ===
user_info = "Rushi | rushi@example.com | ID:abc123xyz"
user_hash = hashlib.sha256(user_info.encode()).hexdigest()
seed = int(user_hash, 16)

# === 2. Video + Logo Load ===
cap = cv2.VideoCapture("input_video.mp4")
if not cap.isOpened():
    print("❌ Cannot open video")
    exit()

logo = cv2.imread("ott_logo.png", cv2.IMREAD_UNCHANGED)  # Read with alpha channel
if logo is None or len(logo.shape) < 3 or logo.shape[2] != 4:
    print("❌ Logo must be a transparent PNG (RGBA)")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter("output_watermarked_logo.avi", fourcc, fps, (width, height))

# === 3. Create Smooth Movement Path ===
rng = random.Random(seed)
num_points = 15
positions = [(rng.randint(0, width - logo.shape[1]), rng.randint(0, height - logo.shape[0])) for _ in range(num_points)]

# Interpolate between positions
smooth_positions = []
for i in range(len(positions) - 1):
    p1 = np.array(positions[i])
    p2 = np.array(positions[i + 1])
    for t in np.linspace(0, 1, frame_count // (num_points - 1)):
        interp = (1 - t) * p1 + t * p2
        smooth_positions.append(tuple(interp.astype(int)))

# Pad if needed
while len(smooth_positions) < frame_count:
    smooth_positions.append(smooth_positions[-1])

# === 4. Overlay Logo per Frame ===
frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret or frame_idx >= len(smooth_positions):
        break

    x, y = smooth_positions[frame_idx]

    # Get region of interest
    h, w = logo.shape[:2]
    if y + h > height or x + w > width:
        frame_idx += 1
        continue

    roi = frame[y:y+h, x:x+w]

    # Split channels of logo
    logo_bgr = logo[:, :, :3]
    alpha_mask = logo[:, :, 3] / 255.0 * 0.4  # 40% visible

    # Blend logo onto the frame
    for c in range(3):
        roi[:, :, c] = roi[:, :, c] * (1 - alpha_mask) + logo_bgr[:, :, c] * alpha_mask

    frame[y:y+h, x:x+w] = roi
    out.write(frame)
    frame_idx += 1

cap.release()
out.release()
print("✅ Watermarked video created: output_watermarked_logo.avi")
