#!/usr/bin/env python3
import sitecustomize  # noqa: F401

import json
import shutil
import unittest
from pathlib import Path

import cv2
import numpy as np

from ultimate_detector import normalize_user_database, scan_video


class UltimateDetectorTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(__file__).resolve().parent / "test_workspace_ultimate"
        if self.work.exists():
            shutil.rmtree(self.work, ignore_errors=True)
        self.work.mkdir()

        self.logo_path = self.work / "logo.png"
        self.video_path = self.work / "video.avi"
        self.users_path = self.work / "users.csv"

        logo = np.zeros((24, 32, 3), dtype=np.uint8)
        cv2.rectangle(logo, (2, 2), (29, 21), (255, 255, 255), -1)
        cv2.line(logo, (4, 4), (27, 19), (0, 0, 0), 2)
        cv2.line(logo, (27, 4), (4, 19), (0, 0, 0), 2)
        cv2.imwrite(str(self.logo_path), logo)

        writer = cv2.VideoWriter(
            str(self.video_path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            10,
            (160, 120),
        )
        for frame_index in range(8):
            frame = np.full((120, 160, 3), 35, dtype=np.uint8)
            x = 50 + frame_index % 2
            y = 40
            frame[y : y + logo.shape[0], x : x + logo.shape[1]] = logo
            cv2.putText(frame, "TEST123", (45, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            writer.write(frame)
        writer.release()

        self.users_path.write_text(
            "name,email,user_id\n"
            "Test User,test@example.com,TEST123\n",
            encoding="utf-8",
        )

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def test_normalize_user_database_accepts_lowercase_columns(self):
        users = normalize_user_database(self.users_path)

        self.assertEqual(list(users.columns), ["UserID", "Name", "Email"])
        self.assertEqual(users.iloc[0]["UserID"], "TEST123")

    def test_scan_video_writes_reports_and_previews(self):
        report = scan_video(
            self.video_path,
            self.logo_path,
            output_dir=self.work / "reports",
            frame_skip=1,
            max_frames=4,
            min_confidence=0.35,
            preview_limit=1,
        )

        self.assertEqual(report["summary"]["frames_analyzed"], 4)
        self.assertGreaterEqual(report["summary"]["watermark_detections"], 1)

        json_path = Path(report["outputs"]["json"])
        csv_path = Path(report["outputs"]["csv"])
        self.assertTrue(json_path.exists())
        self.assertTrue(csv_path.exists())

        saved_report = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(saved_report["report_id"], report["report_id"])

        preview = report["detections"][0].get("preview_image")
        self.assertTrue(preview)
        self.assertTrue(Path(preview).exists())


if __name__ == "__main__":
    unittest.main()
