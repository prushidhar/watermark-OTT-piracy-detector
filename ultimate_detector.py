#!/usr/bin/env python3
import sitecustomize  # noqa: F401

import argparse
import csv
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import pandas as pd

from gui_detector_ import (
    extract_frame_text_candidates,
    extract_text_from_roi,
    fast_watermark_detection,
    prepare_frame_for_detection,
    scale_detection_result,
    search_user_in_database,
    tesseract_available,
)
from motion_fingerprint import identify_user_by_motion, is_plausible_motion_step
from user_db import normalize_user_database  # re-exported for tests and CLI helpers

@dataclass
class VideoMetadata:
    frame_count: int
    fps: float
    width: int
    height: int
    duration_seconds: float


@dataclass
class WatermarkDetection:
    frame: int
    timestamp_seconds: float
    confidence: float
    method: str
    x: int
    y: int
    width: int
    height: int
    extracted_texts: list[str]
    user: Optional[dict[str, Any]]
    preview_image: Optional[str] = None


def get_video_metadata(capture: cv2.VideoCapture) -> VideoMetadata:
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 0.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    duration_seconds = frame_count / fps if fps > 0 else 0.0
    return VideoMetadata(
        frame_count=frame_count,
        fps=fps,
        width=width,
        height=height,
        duration_seconds=duration_seconds,
    )


def clamp_box(x: int, y: int, width: int, height: int, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
    x = max(0, min(int(x), max(0, frame_width - 1)))
    y = max(0, min(int(y), max(0, frame_height - 1)))
    width = max(1, min(int(width), frame_width - x))
    height = max(1, min(int(height), frame_height - y))
    return x, y, width, height


def roi_regions_for_box(x: int, y: int, width: int, height: int, frame_width: int, frame_height: int) -> list[tuple[int, int, int, int]]:
    """Return OCR regions around a detection as x1, y1, x2, y2 boxes."""
    return [
        (
            max(0, x - 12),
            max(0, y - 12),
            min(frame_width, x + width + 24),
            min(frame_height, y + height + 24),
        ),
        (
            max(0, x - 70),
            max(0, y - 45),
            min(frame_width, x + width + 140),
            min(frame_height, y + height + 80),
        ),
        (
            max(0, x - 60),
            max(0, y - 70),
            min(frame_width, x + width + 120),
            min(frame_height, y + 28),
        ),
        (
            max(0, x - 60),
            max(0, y + height - 8),
            min(frame_width, x + width + 120),
            min(frame_height, y + height + 70),
        ),
    ]


def collect_ocr_texts(frame, box: tuple[int, int, int, int]) -> list[str]:
    x, y, width, height = box
    frame_height, frame_width = frame.shape[:2]
    texts: list[str] = list(extract_frame_text_candidates(frame))

    for x1, y1, x2, y2 in roi_regions_for_box(x, y, width, height, frame_width, frame_height):
        if x2 <= x1 or y2 <= y1:
            continue
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        try:
            texts.extend(extract_text_from_roi(roi))
        except Exception:
            continue

    unique: list[str] = []
    for text in texts:
        if text and text not in unique:
            unique.append(text)
    return unique


def annotate_preview(frame, detection: WatermarkDetection, output_path: Path) -> None:
    annotated = frame.copy()
    p1 = (detection.x, detection.y)
    p2 = (detection.x + detection.width, detection.y + detection.height)
    cv2.rectangle(annotated, p1, p2, (0, 0, 255), 3)

    user_label = ""
    if detection.user:
        user_label = f" | {detection.user.get('Name', 'Unknown')}"

    label = f"{detection.confidence:.2f} {detection.method}{user_label}"
    label_y = max(28, detection.y - 12)
    cv2.putText(
        annotated,
        label[:90],
        (detection.x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), annotated)


def summarize_users(detections: list[WatermarkDetection]) -> list[dict[str, Any]]:
    by_user: dict[str, dict[str, Any]] = {}
    for detection in detections:
        if not detection.user:
            continue

        user_id = str(detection.user.get("UserID") or detection.user.get("Email") or detection.user.get("Name"))
        entry = by_user.setdefault(
            user_id,
            {
                "UserID": detection.user.get("UserID", ""),
                "Name": detection.user.get("Name", ""),
                "Email": detection.user.get("Email", ""),
                "frames": [],
                "first_timestamp_seconds": detection.timestamp_seconds,
                "max_confidence": 0.0,
                "matches": [],
            },
        )
        entry["frames"].append(detection.frame)
        entry["first_timestamp_seconds"] = min(entry["first_timestamp_seconds"], detection.timestamp_seconds)
        entry["max_confidence"] = max(entry["max_confidence"], detection.confidence)
        for match in detection.user.get("matches", []):
            if match not in entry["matches"]:
                entry["matches"].append(match)

    users = list(by_user.values())
    users.sort(key=lambda item: (-len(item["frames"]), -item["max_confidence"], item["UserID"]))
    return users


def write_reports(report: dict[str, Any], output_dir: str | os.PathLike[str]) -> tuple[Path, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    report_id = report["report_id"]
    json_path = output / f"{report_id}.json"
    csv_path = output / f"{report_id}.csv"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "frame",
                "timestamp_seconds",
                "confidence",
                "method",
                "x",
                "y",
                "width",
                "height",
                "user_id",
                "name",
                "email",
                "matches",
                "extracted_texts",
                "preview_image",
            ],
        )
        writer.writeheader()
        for detection in report["detections"]:
            user = detection.get("user") or {}
            writer.writerow(
                {
                    "frame": detection["frame"],
                    "timestamp_seconds": f"{detection['timestamp_seconds']:.3f}",
                    "confidence": f"{detection['confidence']:.4f}",
                    "method": detection["method"],
                    "x": detection["x"],
                    "y": detection["y"],
                    "width": detection["width"],
                    "height": detection["height"],
                    "user_id": user.get("UserID", ""),
                    "name": user.get("Name", ""),
                    "email": user.get("Email", ""),
                    "matches": "; ".join(user.get("matches", [])),
                    "extracted_texts": " | ".join(detection.get("extracted_texts", [])),
                    "preview_image": detection.get("preview_image") or "",
                }
            )

    return json_path, csv_path


def scan_video(
    video_path: str | os.PathLike[str],
    logo_path: str | os.PathLike[str],
    users_path: str | os.PathLike[str] | None = None,
    output_dir: str | os.PathLike[str] = "reports",
    frame_skip: int = 5,
    max_frames: int | None = None,
    min_confidence: float = 0.45,
    preview_limit: int = 5,
    allow_pattern_user_match: bool = False,
    debug: bool = False,
) -> dict[str, Any]:
    video = Path(video_path)
    logo = Path(logo_path)
    if not video.exists():
        raise FileNotFoundError(f"Video not found: {video}")
    if not logo.exists():
        raise FileNotFoundError(f"Logo not found: {logo}")
    if frame_skip < 1:
        raise ValueError("frame_skip must be at least 1")

    users = normalize_user_database(users_path) if users_path else None

    logo_gray = cv2.imread(str(logo), cv2.IMREAD_GRAYSCALE)
    if logo_gray is None:
        raise ValueError(f"Could not read logo image: {logo}")

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video}")

    metadata = get_video_metadata(capture)
    detections: list[WatermarkDetection] = []
    motion_positions: dict[int, tuple[int, int]] = {}
    previous_detection_xy: Optional[tuple[int, int]] = None
    previous_detection_frame: Optional[int] = None
    frames_read = 0
    frames_analyzed = 0
    report_id = f"watermark_scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    preview_dir = Path(output_dir) / f"{report_id}_previews"

    try:
        while True:
            if max_frames is not None and frames_read >= max_frames:
                break

            ok, frame = capture.read()
            if not ok:
                break

            frame_number = frames_read
            frames_read += 1

            if frame_number % frame_skip != 0:
                continue

            frames_analyzed += 1
            detect_frame, detect_scale = prepare_frame_for_detection(frame)
            scaled_logo = logo_gray if detect_scale == 1.0 else cv2.resize(
                logo_gray,
                (
                    max(1, int(logo_gray.shape[1] * detect_scale)),
                    max(1, int(logo_gray.shape[0] * detect_scale)),
                ),
            )
            result = scale_detection_result(
                fast_watermark_detection(detect_frame, scaled_logo, frame_number, debug=debug),
                detect_scale,
            )
            if not result:
                continue

            confidence, location, width, height, method = result
            confidence = float(confidence)
            if confidence < min_confidence:
                continue

            x, y = location
            frame_delta = (
                frame_number - previous_detection_frame
                if previous_detection_frame is not None
                else frame_skip
            )
            if not is_plausible_motion_step(x, y, previous_detection_xy, frame_delta):
                continue

            previous_detection_xy = (x, y)
            previous_detection_frame = frame_number
            motion_positions[frame_number] = (x, y)

            x, y, width, height = clamp_box(x, y, width, height, frame.shape[1], frame.shape[0])
            timestamp_seconds = frame_number / metadata.fps if metadata.fps > 0 else 0.0

            extracted_texts: list[str] = []
            user = None
            if users is not None:
                extracted_texts = collect_ocr_texts(frame, (x, y, width, height))
                user = search_user_in_database(extracted_texts, users) if extracted_texts else None
                if user and user.get("match_type") == "pattern" and not allow_pattern_user_match:
                    user = None

            detection = WatermarkDetection(
                frame=int(frame_number),
                timestamp_seconds=float(timestamp_seconds),
                confidence=confidence,
                method=str(method),
                x=int(x),
                y=int(y),
                width=int(width),
                height=int(height),
                extracted_texts=extracted_texts,
                user=user,
            )

            if preview_limit > 0 and len(detections) < preview_limit:
                preview_path = preview_dir / f"frame_{frame_number:06d}.jpg"
                annotate_preview(frame, detection, preview_path)
                detection.preview_image = str(preview_path)

            detections.append(detection)
    finally:
        capture.release()

    motion_user = None
    if users is not None and motion_positions:
        motion_user = identify_user_by_motion(
            motion_positions,
            users,
            metadata.frame_count,
            metadata.width,
            metadata.height,
            logo_gray.shape[1],
            logo_gray.shape[0],
        )
        if motion_user:
            for detection in detections:
                if detection.user is None:
                    detection.user = motion_user

    detection_dicts = [asdict(detection) for detection in detections]
    suspected_users = summarize_users(detections)
    if motion_user and not suspected_users:
        suspected_users = [
            {
                "UserID": motion_user.get("UserID", ""),
                "Name": motion_user.get("Name", ""),
                "Email": motion_user.get("Email", ""),
                "frames": sorted(motion_positions),
                "first_timestamp_seconds": min(motion_positions) / metadata.fps if metadata.fps > 0 else 0.0,
                "max_confidence": 0.0,
                "matches": motion_user.get("matches", []),
            }
        ]

    report = {
        "report_id": report_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "inputs": {
            "video": str(video),
            "logo": str(logo),
            "users": str(users_path) if users_path else None,
        },
        "settings": {
            "frame_skip": frame_skip,
            "max_frames": max_frames,
            "min_confidence": min_confidence,
            "preview_limit": preview_limit,
            "allow_pattern_user_match": allow_pattern_user_match,
            "tesseract_available": bool(tesseract_available),
        },
        "video": asdict(metadata),
        "summary": {
            "frames_read": frames_read,
            "frames_analyzed": frames_analyzed,
            "watermark_detections": len(detections),
            "user_identifications": sum(1 for detection in detections if detection.user),
            "unique_users": len(suspected_users),
            "motion_path_samples": len(motion_positions),
        },
        "motion_identification": motion_user,
        "suspected_users": suspected_users,
        "detections": detection_dicts,
    }

    json_path, csv_path = write_reports(report, output_dir)
    report["outputs"] = {
        "json": str(json_path),
        "csv": str(csv_path),
        "previews": str(preview_dir) if preview_limit > 0 and detections else None,
    }

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a repeatable watermark and user-identification scan."
    )
    parser.add_argument(
        "--video",
        default="output_visible_watermark.avi",
        help="Video file to scan (use a watermarked export, not the raw source).",
    )
    parser.add_argument("--logo", default="ott_logo.png", help="Logo/watermark image to detect.")
    parser.add_argument(
        "--users",
        default="user_database.csv",
        help="CSV user database (supports UserID/Name/Email or name/email/user_id).",
    )
    parser.add_argument("--output-dir", default="reports", help="Folder for JSON/CSV reports.")
    parser.add_argument("--frame-skip", type=int, default=5, help="Analyze every Nth frame.")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after this many source frames.")
    parser.add_argument("--min-confidence", type=float, default=0.45, help="Minimum detection confidence.")
    parser.add_argument("--preview-limit", type=int, default=5, help="Save annotated previews for first N detections.")
    parser.add_argument("--no-previews", action="store_true", help="Disable annotated preview images.")
    parser.add_argument(
        "--allow-pattern-user-match",
        action="store_true",
        help="Allow fallback pattern-only user matches when OCR cannot read text.",
    )
    parser.add_argument("--debug", action="store_true", help="Print detector-level debug output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    preview_limit = 0 if args.no_previews else args.preview_limit

    report = scan_video(
        video_path=args.video,
        logo_path=args.logo,
        users_path=args.users,
        output_dir=args.output_dir,
        frame_skip=args.frame_skip,
        max_frames=args.max_frames,
        min_confidence=args.min_confidence,
        preview_limit=preview_limit,
        allow_pattern_user_match=args.allow_pattern_user_match,
        debug=args.debug,
    )

    summary = report["summary"]
    outputs = report["outputs"]
    print("Ultimate watermark scan complete")
    print(f"Frames analyzed: {summary['frames_analyzed']} of {summary['frames_read']} read")
    print(f"Watermark detections: {summary['watermark_detections']}")
    print(f"User identifications: {summary['user_identifications']}")
    if report.get("motion_identification"):
        motion = report["motion_identification"]
        print(
            "Motion fingerprint match: "
            f"{motion.get('Name', 'Unknown')} ({motion.get('Email', 'Unknown')})"
        )
    print(f"JSON report: {outputs['json']}")
    print(f"CSV report: {outputs['csv']}")
    if outputs.get("previews"):
        print(f"Preview frames: {outputs['previews']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
