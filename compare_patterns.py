import sitecustomize  # noqa: F401
import hashlib
import random
import numpy as np

# === 1. Load Decoded Pattern ===
def load_decoded_pattern(file_path):
    decoded = []
    with open(file_path, "r") as f:
        for line in f:
            parts = line.strip().split(',')
            if parts[1] == '-' or parts[2] == '-':
                decoded.append(None)
            else:
                decoded.append((int(parts[1]), int(parts[2])))
    return decoded

# === 2. Simulate Known User Patterns ===
def generate_user_path(user_info, frame_count=300, video_width=640, video_height=360, logo_w=100, logo_h=100):
    user_hash = hashlib.sha256(user_info.encode()).hexdigest()
    seed = int(user_hash, 16)
    rng = random.Random(seed)

    key_points = 4
    positions = [(rng.randint(0, video_width - logo_w), rng.randint(0, video_height - logo_h))
                 for _ in range(key_points)]

    path = []
    for i in range(len(positions) - 1):
        p1 = np.array(positions[i])
        p2 = np.array(positions[i + 1])
        for t in np.linspace(0, 1, frame_count // (key_points - 1)):
            interp = (1 - t) * p1 + t * p2
            path.append(tuple(interp.astype(int)))

    while len(path) < frame_count:
        path.append(path[-1])
    return path

# === 3. Compare Movement Paths ===
def compare_paths(decoded, generated):
    valid_points = [(dx, dy, gx, gy)
                    for (d, g) in zip(decoded, generated) if d and g
                    for dx, dy, gx, gy in [(d[0], d[1], g[0], g[1])]]

    if not valid_points:
        return float('inf')

    diffs = [np.sqrt((dx - gx) ** 2 + (dy - gy) ** 2) for dx, dy, gx, gy in valid_points]
    return sum(diffs) / len(diffs)

# === 4. Compare with All Users ===
decoded_pattern = load_decoded_pattern("decoded_pattern.txt")

users = [
    "Rushi | rushi@example.com | ID:abc123xyz",
    "Ajay | ajay@test.com | ID:user002",
    "Meena | meena@ott.com | ID:user003",
    "Rahul | rahul@prime.com | ID:user004",
    "Sita | sita@hotstar.com | ID:user005"
]

best_match = None
lowest_score = float('inf')

print("\n🔍 Comparing against user database...\n")
for user in users:
    generated_path = generate_user_path(user, frame_count=len(decoded_pattern))
    score = compare_paths(decoded_pattern, generated_path)
    print(f"{user} ➜ Similarity Score: {score:.2f}")
    if score < lowest_score:
        lowest_score = score
        best_match = user

print("\n✅ Most likely user who leaked the file:")
print(f"👤 {best_match} (Score: {lowest_score:.2f})")
