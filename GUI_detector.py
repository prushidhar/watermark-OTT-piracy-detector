import sitecustomize  # noqa: F401
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk, scrolledtext
import pandas as pd
import pytesseract
import hashlib
import os
from datetime import datetime
import json
import threading
import time

# Configure Tesseract path (adjust based on your installation)
try:
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
except:
    pass  # Tesseract might be in PATH

# Global variables for user database
user_database = None
detection_running = False
current_thread = None

# -----------------------------
# Enhanced Detection Function
# -----------------------------
def detect_logo_positions_robust(video_path, logo_path, progress_callback=None, user_db=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception(f"❌ Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    detections = []
    user_detections = []  # Store user identification results
    
    # Skip frames for faster processing (analyze every 5th frame)
    frame_skip = 5
    actual_frames_to_process = max(1, total_frames // frame_skip)

    # Load logo
    logo_img = cv2.imread(logo_path, cv2.IMREAD_COLOR)
    if logo_img is None:
        raise Exception(f"❌ Could not load logo image: {logo_path}")
    logo_gray = cv2.cvtColor(logo_img, cv2.COLOR_BGR2GRAY)

    # ORB setup with reduced features for speed
    orb = cv2.ORB_create(500)  # Reduced from 1000 for speed
    kp_logo, des_logo = orb.detectAndCompute(logo_gray, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    frame_idx = 0
    processed_frames = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Skip frames for faster processing
        if frame_idx % frame_skip != 0:
            frame_idx += 1
            continue
            
        processed_frames += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ORB detection
        kp_frame, des_frame = orb.detectAndCompute(gray, None)
        found = False

        if des_frame is not None and des_logo is not None:
            try:
                matches = bf.knnMatch(des_logo, des_frame, k=2)
                good = []
                
                # Filter matches safely
                for match_pair in matches:
                    if len(match_pair) == 2:
                        m, n = match_pair
                        if m.distance < 0.75 * n.distance:
                            good.append(m)

                if len(good) > 10:  # Reduced threshold for speed
                    src_pts = np.float32([kp_logo[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                    dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

                    if H is not None:
                        h, w = logo_gray.shape
                        pts = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
                        dst = cv2.perspectiveTransform(pts, H)
                        x, y, w_box, h_box = cv2.boundingRect(dst)
                        detections.append((frame_idx, (x, y, w_box, h_box)))
                        found = True
            except Exception as e:
                # Continue if ORB matching fails
                pass

        # Fallback: template matching (faster version)
        if not found:
            try:
                # Resize for faster template matching
                scale_factor = 0.5
                small_gray = cv2.resize(gray, None, fx=scale_factor, fy=scale_factor)
                small_logo = cv2.resize(logo_gray, None, fx=scale_factor, fy=scale_factor)
                
                res = cv2.matchTemplate(small_gray, small_logo, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                
                if max_val > 0.6:  # Slightly lower threshold for speed
                    # Scale back to original coordinates
                    x = int(max_loc[0] / scale_factor)
                    y = int(max_loc[1] / scale_factor)
                    h, w = logo_gray.shape
                    detections.append((frame_idx, (x, y, w, h)))
                    found = True
            except Exception as e:
                # Continue if template matching fails
                pass

        # User identification if watermark detected and user database provided
        if found and user_db is not None:
            try:
                # Extract region around detected logo for OCR
                if len(detections) > 0:
                    last_detection = detections[-1]
                    x, y, w_box, h_box = last_detection[1]
                    
                    # Expand region for potential text
                    roi_x = max(0, x - 50)
                    roi_y = max(0, y - 20)
                    roi_w = min(frame.shape[1] - roi_x, w_box + 100)
                    roi_h = min(frame.shape[0] - roi_y, h_box + 40)
                    
                    roi = frame[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]
                    
                    if roi.size > 0:
                        # OCR to extract text (with timeout protection)
                        text = pytesseract.image_to_string(roi, config='--psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz@.').strip()
                        
                        # Search for user in database
                        user_found = search_user_in_database(text, user_db)
                        if user_found:
                            user_detections.append((frame_idx, user_found, (x, y, w_box, h_box)))
            except Exception as e:
                # Continue processing even if OCR fails
                pass

        # Update progress more frequently but safely
        if progress_callback and processed_frames % 10 == 0:
            progress_percent = int((processed_frames / actual_frames_to_process) * 100)
            progress_callback(min(progress_percent, 100))

        frame_idx += 1
        
        # Check if detection was cancelled
        if current_thread is not None and not detection_running:
            break
        
        # Allow other threads to run
        time.sleep(0.001)

    cap.release()
    return detections, user_detections

# -----------------------------
# User Database Search Function
# -----------------------------
def search_user_in_database(extracted_text, user_db):
    """Search for user information in the extracted text"""
    if user_db is None:
        return None
    
    extracted_text = extracted_text.lower()
    
    for _, row in user_db.iterrows():
        # Check for UserID, Name, or Email in extracted text
        candidates = [
            str(row.get("UserID", "")).lower().strip(),
            str(row.get("Name", "")).lower().strip(),
            str(row.get("Email", "")).lower().strip(),
        ]
        if any(candidate and candidate in extracted_text for candidate in candidates):
            return {
                "UserID": row.get("UserID", "Unknown"),
                "Name": row.get("Name", "Unknown"),
                "Email": row.get("Email", "Unknown")
            }
    return None

def load_user_database():
    """Load user database from CSV file"""
    global user_database
    file_path = filedialog.askopenfilename(
        title="Select User Database (CSV)",
        filetypes=[("CSV files", "*.csv")]
    )
    
    if file_path:
        try:
            user_database = pd.read_csv(file_path)
            required_columns = {"UserID", "Name", "Email"}
            if not required_columns.issubset(user_database.columns):
                messagebox.showerror("Error", "CSV must contain columns: UserID, Name, Email")
                user_database = None
                return False
            
            db_status_label.config(
                text=f"✅ Database loaded: {len(user_database)} users",
                fg="green"
            )
            return True
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load database: {str(e)}")
            user_database = None
            return False
    return False

def save_detection_report(detections, user_detections, video_path, logo_path):
    """Save detailed detection report"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = f"detection_report_{timestamp}.json"
    
    report = {
        "timestamp": datetime.now().isoformat(),
        "video_file": os.path.basename(video_path),
        "logo_file": os.path.basename(logo_path),
        "total_logo_detections": len(detections),
        "user_identifications": len(user_detections),
        "detections": [
            {"frame": int(frame), "position": [int(x) for x in pos]}
            for frame, pos in detections
        ],
        "user_detections": [
            {
                "frame": int(frame),
                "user_info": user_info,
                "position": [int(x) for x in pos]
            }
            for frame, user_info, pos in user_detections
        ]
    }
    
    try:
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        return report_file
    except Exception as e:
        print(f"Failed to save report: {e}")
        return None

# -----------------------------
# Enhanced GUI Application
# -----------------------------
def run_detector():
    global detection_running, current_thread
    
    if detection_running:
        # Cancel current detection
        detection_running = False
        if current_thread and current_thread.is_alive():
            # Thread will check detection_running flag and exit
            pass
        detect_btn.config(state="normal", text="🎯 Start Watermark Detection")
        cancel_btn.pack_forget()
        status_label.config(text="❌ Detection cancelled", fg="orange")
        return
    
    video_path = filedialog.askopenfilename(
        title="Select Video",
        filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
    )
    if not video_path:
        return
    
    logo_path = filedialog.askopenfilename(
        title="Select Logo/Watermark",
        filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")]
    )
    if not logo_path:
        return

    # Start detection in a separate thread to keep GUI responsive
    detection_running = True
    current_thread = threading.Thread(
        target=run_detection_process,
        args=(video_path, logo_path),
        daemon=True
    )
    current_thread.start()

def run_detection_process(video_path, logo_path):
    """Run detection in background thread"""
    global detection_running
    
    try:
        # Reset progress and results on main thread
        root.after(0, lambda: progress.config(value=0))
        root.after(0, lambda: results_text.delete(1.0, tk.END))
        root.after(0, lambda: status_label.config(text="🔍 Processing video...", fg="blue"))
        root.after(0, lambda: detect_btn.config(state="normal", text="❌ Cancel Detection"))
        root.after(0, lambda: cancel_btn.pack(pady=5))
        
        def update_progress(value):
            # Update progress bar safely from background thread
            if detection_running:
                root.after(0, lambda: progress.config(value=value))
        
        # Run detection with user database if available
        detections, user_detections = detect_logo_positions_robust(
            video_path, logo_path,
            progress_callback=update_progress,
            user_db=user_database
        )

        # Only update results if detection wasn't cancelled
        if detection_running:
            root.after(0, lambda: display_results(detections, user_detections, video_path, logo_path))
        
    except Exception as e:
        # Handle errors on main thread
        if detection_running:
            root.after(0, lambda: handle_detection_error(str(e)))
    finally:
        # Re-enable button on main thread
        detection_running = False
        root.after(0, lambda: detect_btn.config(state="normal", text="🎯 Start Watermark Detection"))
        root.after(0, lambda: cancel_btn.pack_forget())

def display_results(detections, user_detections, video_path, logo_path):
    """Display detection results in GUI (called on main thread)"""
    # Clear and display results
    results_text.delete(1.0, tk.END)
    results_text.insert(tk.END, f"📊 DETECTION RESULTS\n")
    results_text.insert(tk.END, f"{'='*50}\n\n")
    
    results_text.insert(tk.END, f"📹 Video: {os.path.basename(video_path)}\n")
    results_text.insert(tk.END, f"🎯 Logo: {os.path.basename(logo_path)}\n\n")
    
    if detections:
        results_text.insert(tk.END, f"✅ Logo detected in {len(detections)} frames\n")
        results_text.insert(tk.END, f"📍 Sample detections:\n")
        for i, (frame, pos) in enumerate(detections[:5]):
            results_text.insert(tk.END, f"   Frame {frame}: Position {pos}\n")
        if len(detections) > 5:
            results_text.insert(tk.END, f"   ... and {len(detections)-5} more\n")
    else:
        results_text.insert(tk.END, "❌ No logo detected\n")
    
    if user_detections:
        results_text.insert(tk.END, f"\n👤 USER IDENTIFICATION RESULTS\n")
        results_text.insert(tk.END, f"{'-'*30}\n")
        for frame, user_info, pos in user_detections:
            results_text.insert(tk.END, f"🚨 PIRACY DETECTED!\n")
            results_text.insert(tk.END, f"   Frame: {frame}\n")
            results_text.insert(tk.END, f"   User: {user_info['Name']}\n")
            results_text.insert(tk.END, f"   Email: {user_info['Email']}\n")
            results_text.insert(tk.END, f"   ID: {user_info['UserID']}\n")
            results_text.insert(tk.END, f"   Position: {pos}\n\n")
    
    # Save detailed report
    report_file = save_detection_report(detections, user_detections, video_path, logo_path)
    if report_file:
        results_text.insert(tk.END, f"📄 Report saved: {report_file}\n")
    
    # Update status
    if user_detections:
        status_label.config(text="🚨 PIRACY DETECTED!", fg="red")
    elif detections:
        status_label.config(text="✅ Detection completed", fg="green")
    else:
        status_label.config(text="❌ No watermarks found", fg="orange")

def handle_detection_error(error_msg):
    """Handle detection errors (called on main thread)"""
    results_text.delete(1.0, tk.END)
    results_text.insert(tk.END, f"❌ ERROR: {error_msg}\n")
    status_label.config(text="❌ Error occurred", fg="red")
    messagebox.showerror("Error", error_msg)

def cancel_detection():
    """Request cancellation from the GUI thread."""
    global detection_running
    detection_running = False

def create_gui():
    global root, progress, results_text, status_label, detect_btn, cancel_btn, db_status_label

    # -----------------------------
    # Enhanced GUI Interface
    # -----------------------------
    root = tk.Tk()
    root.title("OTT Anti-Piracy Detection System v2.0")
    root.geometry("800x700")
    root.configure(bg="#f0f0f0")

    # Header
    header_frame = tk.Frame(root, bg="#2c3e50", height=80)
    header_frame.pack(fill="x", pady=(0, 10))
    header_frame.pack_propagate(False)

    header_label = tk.Label(
        header_frame,
        text="🛡️ OTT Anti-Piracy Detection System",
        font=("Arial", 18, "bold"),
        fg="white",
        bg="#2c3e50"
    )
    header_label.pack(expand=True)

    # Control Frame
    control_frame = tk.Frame(root, bg="#f0f0f0")
    control_frame.pack(fill="x", padx=20, pady=10)

    # Database section
    db_frame = tk.LabelFrame(control_frame, text="User Database", font=("Arial", 10, "bold"), bg="#f0f0f0")
    db_frame.pack(fill="x", pady=(0, 10))

    db_btn = tk.Button(
        db_frame,
        text="📁 Load User Database (CSV)",
        command=load_user_database,
        font=("Arial", 10),
        bg="#3498db",
        fg="white",
        pady=5
    )
    db_btn.pack(side="left", padx=5, pady=5)

    db_status_label = tk.Label(
        db_frame,
        text="❌ No database loaded",
        font=("Arial", 9),
        fg="red",
        bg="#f0f0f0"
    )
    db_status_label.pack(side="left", padx=10)

    # Detection section
    detection_frame = tk.LabelFrame(control_frame, text="Detection", font=("Arial", 10, "bold"), bg="#f0f0f0")
    detection_frame.pack(fill="x", pady=(0, 10))

    detect_btn = tk.Button(
        detection_frame,
        text="🎯 Start Watermark Detection",
        command=run_detector,
        font=("Arial", 12, "bold"),
        bg="#e74c3c",
        fg="white",
        pady=8
    )
    detect_btn.pack(pady=10)

    # Cancel button (initially hidden)
    cancel_btn = tk.Button(
        detection_frame,
        text="❌ Cancel",
        command=cancel_detection,
        font=("Arial", 10),
        bg="#f39c12",
        fg="white",
        pady=5
    )
    # Don't pack initially - will be shown during detection

    # Progress section
    progress_frame = tk.Frame(root, bg="#f0f0f0")
    progress_frame.pack(fill="x", padx=20, pady=10)

    progress_label = tk.Label(progress_frame, text="Progress:", font=("Arial", 10), bg="#f0f0f0")
    progress_label.pack(anchor="w")

    progress = ttk.Progressbar(
        progress_frame,
        orient="horizontal",
        length=400,
        mode="determinate",
        maximum=100
    )
    progress.pack(fill="x", pady=5)

    # Status
    status_label = tk.Label(
        progress_frame,
        text="Ready to detect watermarks",
        font=("Arial", 10),
        fg="blue",
        bg="#f0f0f0"
    )
    status_label.pack(anchor="w", pady=5)

    # Results section
    results_frame = tk.LabelFrame(root, text="Detection Results", font=("Arial", 10, "bold"), bg="#f0f0f0")
    results_frame.pack(fill="both", expand=True, padx=20, pady=10)

    results_text = scrolledtext.ScrolledText(
        results_frame,
        height=15,
        font=("Consolas", 9),
        bg="#2c3e50",
        fg="#ecf0f1",
        insertbackground="white"
    )
    results_text.pack(fill="both", expand=True, padx=5, pady=5)

    # Initial message
    results_text.insert(tk.END, "🛡️ OTT Anti-Piracy Detection System Ready\n")
    results_text.insert(tk.END, "="*50 + "\n\n")
    results_text.insert(tk.END, "Instructions:\n")
    results_text.insert(tk.END, "1. Load user database (CSV with UserID, Name, Email columns)\n")
    results_text.insert(tk.END, "2. Click 'Start Watermark Detection'\n")
    results_text.insert(tk.END, "3. Select video file and logo/watermark image\n")
    results_text.insert(tk.END, "4. Wait for analysis results\n\n")
    results_text.insert(tk.END, "The system will detect watermarks and identify users for anti-piracy enforcement.\n")

    root.mainloop()


def main():
    create_gui()


if __name__ == '__main__':
    main()
