import sitecustomize  # noqa: F401
import cv2
import hashlib
import numpy as np
import random

# ========== USER DETAILS ==========
user_data = "Rushi | rushi@example.com | ID:abc123xyz"

# ========== INPUT / OUTPUT ==========
video_path = "input_video.mp4"
output_path = "output_visible_watermark.avi"
logo_path = "ott_logo.png"  # PNG logo with transparent background

# ========== LOAD LOGO ==========
logo = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)  # Read with alpha channel
if logo is None:
    print("❌ Logo image not found!")
    exit()

logo_height, logo_width = logo.shape[:2]

# ========== LOAD VIDEO ==========
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("❌ Cannot open input video.")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

# ========== FUNCTION: Overlay with Alpha ==========
def overlay_transparent(frame, overlay, x, y, alpha=0.15):
    h, w = overlay.shape[:2]
    if y + h > frame.shape[0] or x + w > frame.shape[1]:
        return  # Skip if out of bounds

    if overlay.shape[2] == 4:
        overlay_rgb = overlay[..., :3]
        mask = overlay[..., 3:] / 255.0
    else:
        overlay_rgb = overlay
        mask = np.ones((h, w, 1))

    roi = frame[y:y+h, x:x+w]
    blended = (1 - alpha * mask) * roi + alpha * mask * overlay_rgb
    frame[y:y+h, x:x+w] = blended.astype(np.uint8)

# ========== FUNCTION: Generate Unique Path ==========
def generate_path(user_data, total_frames):
    user_hash = hashlib.sha256(user_data.encode()).hexdigest()
    seed = int(user_hash, 16)
    rng = random.Random(seed)

    margin = 40
    positions = [
        (rng.randint(margin, margin + 20), rng.randint(margin, margin + 20)),  # top-left
        (frame_width - logo_width - rng.randint(margin, 60), margin),          # top-right
        (frame_width - logo_width - rng.randint(margin, 60), frame_height - logo_height - margin),  # bottom-right
        (rng.randint(margin, 60), frame_height - logo_height - rng.randint(margin, 40))             # bottom-left
    ]

    path = []
    for i in range(len(positions) - 1):
        p1 = np.array(positions[i])
        p2 = np.array(positions[i + 1])
        steps = total_frames // (len(positions) - 1)
        for t in np.linspace(0, 1, steps):
            interp = (1 - t) * p1 + t * p2
            jitter = np.array([rng.randint(-2, 2), rng.randint(-2, 2)])  # tiny randomness
            point = np.clip(interp + jitter, [0, 0], [frame_width - logo_width, frame_height - logo_height])
            path.append(tuple(point.astype(int)))

    # Loop it if needed
    while len(path) < total_frames:
        path.append(path[-1])
    return path

# ========== GENERATE USER-SPECIFIC PATH ==========
motion_path = generate_path(user_data, frame_count)

# ========== PROCESS EACH FRAME ==========
frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    x, y = motion_path[frame_idx]
    overlay_transparent(frame, logo, x, y, alpha=0.15)  # semi-transparent
    out.write(frame)
    frame_idx += 1

cap.release()
out.release()
print("✅ Watermarked video created:", output_path)
