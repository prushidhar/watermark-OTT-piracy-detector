import sitecustomize  # noqa: F401
import cv2
import hashlib
import random

# === 1. USER DATA TO DISPLAY ===
user_info = "Rushi | rushi@example.com | ID:abc123xyz"
user_hash = hashlib.sha256(user_info.encode()).hexdigest()
seed = int(user_hash, 16)

# === 2. Open video ===
cap = cv2.VideoCapture("input_video.mp4")
if not cap.isOpened():
    print("❌ Cannot open input video")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter("output_strong_watermark.avi", fourcc, fps, (width, height))

# === 3. Generate 3 random positions per frame ===
rng = random.Random(seed)
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 0.7
color = (0, 0, 255)  # Red
thickness = 2
alpha = 0.3  # Transparency

# === 4. Process frames ===
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Create a transparent layer
    overlay = frame.copy()

    # Draw watermark in 3 places per frame
    for _ in range(3):
        x = rng.randint(0, width - 250)
        y = rng.randint(40, height - 20)
        cv2.putText(overlay, user_info, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

    # Blend transparent text onto video
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    out.write(frame)
    frame_idx += 1

cap.release()
out.release()
print("Watermarked video saved as output_strong_watermark.avi")
