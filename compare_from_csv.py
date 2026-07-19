import sitecustomize  # noqa: F401
import hashlib
import random
import numpy as np
import csv

from motion_fingerprint import format_user_info, generate_logo_motion_path, score_motion_match


def load_decoded_pattern(file_path):
    decoded = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 3 or parts[1] == '-' or parts[2] == '-':
                decoded.append(None)
            else:
                decoded.append((int(parts[1]), int(parts[2])))
    return decoded


def compare_paths(decoded, generated):
    valid_points = [
        (detected_x, detected_y, expected_x, expected_y)
        for detected, expected in zip(decoded, generated)
        if detected and expected
        for detected_x, detected_y, expected_x, expected_y in [
            (detected[0], detected[1], expected[0], expected[1])
        ]
    ]

    if not valid_points:
        return float('inf')

    diffs = [np.sqrt((detected_x - expected_x) ** 2 + (detected_y - expected_y) ** 2)
             for detected_x, detected_y, expected_x, expected_y in valid_points]
    return sum(diffs) / len(diffs)


def main():
    decoded_pattern = load_decoded_pattern("decoded_pattern.txt")
    user_scores = []

    with open("user_database.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [h.strip().replace('\ufeff', '') for h in reader.fieldnames]
        print("Detected headers:", reader.fieldnames)

        for row in reader:
            try:
                name = row['name'].strip()
                email = row['email'].strip()
                user_id = row['user_id'].strip()

                user_info = format_user_info(name, email, user_id)
                generated_path = generate_logo_motion_path(
                    user_info,
                    frame_count=len(decoded_pattern),
                    frame_width=4096,
                    frame_height=2160,
                    logo_width=100,
                    logo_height=100,
                )
                detected_positions = {
                    index: position
                    for index, position in enumerate(decoded_pattern)
                    if position is not None
                }
                score, _ = score_motion_match(detected_positions, generated_path)
                user_scores.append((name, email, user_id, score))
            except KeyError as e:
                print(f"Missing column in CSV: {e}")
                continue

    user_scores.sort(key=lambda x: x[3])
    best_user = user_scores[0]

    print("\nSuspected pirate account:")
    print(f"Name: {best_user[0]}")
    print(f"Email: {best_user[1]}")
    print(f"User ID: {best_user[2]}")
    print(f"Match Score: {best_user[3]:.2f}")

    with open("piracy_report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Email", "User ID", "Match Score"])
        writer.writerows(user_scores)

    print("\nFull comparison saved as piracy_report.csv")


if __name__ == "__main__":
    main()
