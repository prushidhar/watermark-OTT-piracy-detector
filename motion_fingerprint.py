"""Motion-path fingerprinting for per-user logo watermarks."""

from __future__ import annotations

import hashlib
import random
from typing import Any, Optional

import numpy as np
import pandas as pd


def format_user_info(name: str, email: str, user_id: str) -> str:
    return f"{name} | {email} | ID:{user_id}"


def generate_logo_motion_path(
    user_info: str,
    frame_count: int,
    frame_width: int,
    frame_height: int,
    logo_width: int,
    logo_height: int,
) -> list[tuple[int, int]]:
    """Recreate the logo motion path used by decode_watermark.py."""
    user_hash = hashlib.sha256(user_info.encode()).hexdigest()
    rng = random.Random(int(user_hash, 16))

    margin = 40
    positions = [
        (rng.randint(margin, margin + 20), rng.randint(margin, margin + 20)),
        (frame_width - logo_width - rng.randint(margin, 60), margin),
        (
            frame_width - logo_width - rng.randint(margin, 60),
            frame_height - logo_height - margin,
        ),
        (
            rng.randint(margin, 60),
            frame_height - logo_height - rng.randint(margin, 40),
        ),
    ]

    path: list[tuple[int, int]] = []
    segment_count = max(1, len(positions) - 1)
    steps = max(1, frame_count // segment_count)

    for index in range(len(positions) - 1):
        start = np.array(positions[index], dtype=float)
        end = np.array(positions[index + 1], dtype=float)
        for t in np.linspace(0, 1, steps):
            interp = (1 - t) * start + t * end
            jitter = np.array([rng.randint(-2, 2), rng.randint(-2, 2)], dtype=float)
            point = np.clip(
                interp + jitter,
                [0, 0],
                [frame_width - logo_width, frame_height - logo_height],
            )
            path.append((int(point[0]), int(point[1])))

    if not path:
        path.append((margin, margin))

    while len(path) < frame_count:
        path.append(path[-1])
    return path[:frame_count]


def score_motion_match(
    detected_positions: dict[int, tuple[int, int]],
    expected_path: list[tuple[int, int]],
) -> tuple[float, int]:
    """Return average pixel distance and number of matched frames. Lower is better."""
    if not detected_positions:
        return float("inf"), 0

    distances: list[float] = []
    for frame_number, (x, y) in detected_positions.items():
        if frame_number < 0 or frame_number >= len(expected_path):
            continue
        expected_x, expected_y = expected_path[frame_number]
        distances.append(float(np.hypot(x - expected_x, y - expected_y)))

    if not distances:
        return float("inf"), 0
    return sum(distances) / len(distances), len(distances)


def identify_user_by_motion(
    detected_positions: dict[int, tuple[int, int]],
    users: pd.DataFrame,
    frame_count: int,
    frame_width: int,
    frame_height: int,
    logo_width: int,
    logo_height: int,
    min_matches: int = 3,
    max_average_distance: float = 120.0,
) -> Optional[dict[str, Any]]:
    """Pick the user whose expected motion path best matches observed logo positions."""
    if not detected_positions or users is None or users.empty:
        return None

    best_score = float("inf")
    best_match: Optional[dict[str, Any]] = None

    for _, row in users.iterrows():
        name = str(row.get("Name", "")).strip()
        email = str(row.get("Email", "")).strip()
        user_id = str(row.get("UserID", "")).strip()
        if not name and not email and not user_id:
            continue

        user_info = format_user_info(name, email, user_id)
        expected_path = generate_logo_motion_path(
            user_info,
            frame_count,
            frame_width,
            frame_height,
            logo_width,
            logo_height,
        )
        average_distance, match_count = score_motion_match(detected_positions, expected_path)
        if match_count < min_matches or average_distance > max_average_distance:
            continue
        if average_distance < best_score:
            best_score = average_distance
            best_match = {
                "UserID": user_id,
                "Name": name,
                "Email": email,
                "matches": [
                    f"Motion path match: {match_count} frames, avg distance {average_distance:.1f}px"
                ],
                "extracted_text": "",
                "match_type": "motion",
                "motion_score": average_distance,
                "motion_frames_matched": match_count,
            }

    return best_match


def is_plausible_motion_step(
    x: int,
    y: int,
    previous: Optional[tuple[int, int]],
    frame_delta: int,
    max_pixels_per_frame: float = 80.0,
) -> bool:
    """Reject detections that jump unrealistically between sampled frames."""
    if previous is None or frame_delta <= 0:
        return True
    previous_x, previous_y = previous
    distance = float(np.hypot(x - previous_x, y - previous_y))
    return distance <= max_pixels_per_frame * frame_delta
