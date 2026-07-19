import sitecustomize  # noqa: F401
import cv2
import hashlib
import random
import numpy as np

# === 1. User Info (for unique movement)
user_info = "Rushi | rushi@example.com | ID:abc123xyz"
user_hash = hashlib.sha256(user_info.encode()).hexdigest()
seed = int(user_hash, 16)

# === 2. Open Video
cap = cv2.VideoCapture("input_video.mp4")
if not cap.isOpened():
    print("❌ Cannot open input video")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter("output_smooth_watermark.avi", fourcc, fps, (width, height))

# === 3. Font Settings
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 0.7
color = (0, 0, 255)
thickness = 2
alpha = 0.3

# === 4. Generate Path Points
rng = random.Random(seed)
num_points = 20  # Key points for movement
positions = [(rng.randint(0, width - 250), rng.randint(40, height - 40)) for _ in range(num_points)]

# Interpolate for smoother movement
smooth_positions = []
for i in range(len(positions) - 1):
    start = np.array(positions[i])
    end = np.array(positions[i + 1])
    for t in np.linspace(0, 1, frame_count // (num_points - 1)):
        interp = (1 - t) * start + t * end
        smooth_positions.append(tuple(interp.astype(int)))

# Ensure we have enough positions
while len(smooth_positions) < frame_count:
    smooth_positions.append(smooth_positions[-1])

# === 5. Add Watermark to Each Frame
frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret or frame_idx >= len(smooth_positions):
        break

    x, y = smooth_positions[frame_idx]

    overlay = frame.copy()
    cv2.putText(overlay, user_info, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    out.write(frame)
    frame_idx += 1

cap.release()
out.release()
print("✅ Smooth-moving watermark saved as output_smooth_watermark.avi")
