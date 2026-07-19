import sitecustomize  # noqa: F401
import hashlib
import random

def generate_watermark_pattern(user_id, total_bits, frame_count, width, height):
    """
    Generates a list of (frame_idx, x, y) pixel positions to embed the watermark bits.
    The pattern is unique and repeatable for each user.
    """

    # Step 1: Hash the user ID using SHA-256 to get a secure random seed
    hash_seed = int(hashlib.sha256(user_id.encode()).hexdigest(), 16)
    
    # Step 2: Use this seed to initialize random number generator
    rng = random.Random(hash_seed)

    # Step 3: Create a unique list of pixel/frame positions
    pattern = []
    for _ in range(total_bits):
        frame_idx = rng.randint(0, frame_count - 1)
        x = rng.randint(0, width - 1)
        y = rng.randint(0, height - 1)
        pattern.append((frame_idx, x, y))

    return pattern
# Test example
user_id = "rushi@example.com"
total_bits = 256  # If watermark is 32 characters = 256 bits
frame_count = 100  # Number of frames in video
width, height = 640, 360  # Size of video

pattern = generate_watermark_pattern(user_id, total_bits, frame_count, width, height)

for i in range(10):  # Print first 10 points
    print(f"Bit {i}: Frame {pattern[i][0]}, Pixel ({pattern[i][1]}, {pattern[i][2]})")
