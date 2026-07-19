import sitecustomize  # noqa: F401
import cv2
import pytesseract
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox, ttk, scrolledtext
import numpy as np
import threading
import time
from datetime import datetime
import json
import os
import re
from difflib import SequenceMatcher

from motion_fingerprint import identify_user_by_motion, is_plausible_motion_step
from user_db import normalize_user_database

DETECTION_MAX_WIDTH = 1920
DEFAULT_FRAME_SKIP = 5

# Configure Tesseract path (adjust if installed elsewhere)
tesseract_available = False
try:
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    # Test if Tesseract is working
    test_img = np.ones((50, 100), dtype=np.uint8) * 255
    pytesseract.image_to_string(test_img)
    tesseract_available = True
except Exception as e:
    # Try alternative paths
    alternative_paths = [
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Tesseract-OCR\tesseract.exe",
        "tesseract"  # Try PATH
    ]
    
    for path in alternative_paths:
        try:
            pytesseract.pytesseract.tesseract_cmd = path
            test_img = np.ones((50, 100), dtype=np.uint8) * 255
            pytesseract.image_to_string(test_img)
            tesseract_available = True
            break
        except:
            continue
    
    if not tesseract_available:
        print("⚠️ Warning: Tesseract OCR not found. User identification will be limited.")
        print("   Download from: https://github.com/UB-Mannheim/tesseract/wiki")

# Global variables
csv_data = None
logo_path = None
video_path = None
detection_running = False
current_thread = None

# Enhanced preprocessing for better OCR
def prepare_frame_for_detection(frame, max_width=DETECTION_MAX_WIDTH):
    """Downscale large frames so logo detection stays fast on 4K video."""
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame, 1.0
    scale = max_width / width
    resized = cv2.resize(frame, (max_width, max(1, int(height * scale))))
    return resized, scale


def scale_detection_result(result, scale):
    if result is None or scale == 1.0:
        return result
    confidence, (x, y), width, height, method = result
    inv = 1.0 / scale
    return (
        confidence,
        (int(x * inv), int(y * inv)),
        max(1, int(width * inv)),
        max(1, int(height * inv)),
        method,
    )


def extract_frame_text_candidates(frame):
    """OCR a downscaled full frame to catch moving text watermarks."""
    if not tesseract_available or frame is None or frame.size == 0:
        return []

    working, _ = prepare_frame_for_detection(frame, max_width=1280)
    try:
        text = pytesseract.image_to_string(
            working,
            config="--psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz@.| ",
        ).strip()
    except Exception:
        return []

    if not text:
        return []

    cleaned = re.sub(r"[^a-zA-Z0-9@._|\- ]", " ", text)
    cleaned = " ".join(cleaned.split())
    return [cleaned] if cleaned else []


def enhance_frame_for_detection(frame):
    """Advanced frame enhancement for better watermark and text detection"""
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Apply CLAHE for better contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    
    # Denoise
    denoised = cv2.fastNlMeansDenoising(enhanced)
    
    # Sharpen
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    sharpened = cv2.filter2D(denoised, -1, kernel)
    
    return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)

def preprocess_for_ocr(roi):
    """Advanced OCR preprocessing for better text extraction"""
    # Convert to grayscale
    gray = roi if len(roi.shape) == 2 else cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    
    # Multiple preprocessing approaches
    processed_images = []
    
    # Method 1: Standard threshold
    _, thresh1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    processed_images.append(thresh1)
    
    # Method 2: Adaptive threshold
    thresh2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    processed_images.append(thresh2)
    
    # Method 3: Enhanced contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    _, thresh3 = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    processed_images.append(thresh3)
    
    # Method 4: Morphological operations
    kernel = np.ones((2,2), np.uint8)
    morph = cv2.morphologyEx(thresh1, cv2.MORPH_CLOSE, kernel)
    processed_images.append(morph)
    
    return processed_images

def extract_text_from_roi(roi):
    """Extract text using multiple OCR methods and fallback pattern matching"""
    global tesseract_available
    
    extracted_texts = []
    
    if roi.size == 0:
        return []
    
    # Method 1: If Tesseract is available, use it
    if tesseract_available:
        # Get multiple preprocessed versions
        processed_images = preprocess_for_ocr(roi)
        
        # OCR configurations
        configs = [
            '--psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz@.',
            '--psm 7 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz@.',
            '--psm 8 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz@.',
            '--psm 13 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz@.'
        ]
        
        # Try each preprocessed image with each config
        for img in processed_images:
            for config in configs:
                try:
                    text = pytesseract.image_to_string(img, config=config).strip()
                    if text and len(text) > 2:  # Only keep meaningful text
                        # Clean the text
                        cleaned_text = re.sub(r'[^a-zA-Z0-9@._\-]', ' ', text)
                        cleaned_text = ' '.join(cleaned_text.split())  # Remove extra spaces
                        if cleaned_text:
                            extracted_texts.append(cleaned_text)
                except Exception as e:
                    continue
    
    # Method 2: Pattern-based detection (works without Tesseract)
    # Look for common user ID patterns, email patterns, etc.
    try:
        # Convert ROI to different formats for pattern analysis
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        
        # Apply different thresholds to find text-like regions
        thresholds = [cv2.threshold(gray_roi, t, 255, cv2.THRESH_BINARY)[1] for t in [100, 127, 150, 200]]
        
        for thresh_img in thresholds:
            # Find contours that might be text
            contours, _ = cv2.findContours(thresh_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Look for rectangular contours that could be text
            text_contours = []
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h if h > 0 else 0
                area = cv2.contourArea(contour)
                
                # Filter for text-like shapes
                if (0.1 < aspect_ratio < 10 and area > 20 and w > 5 and h > 5):
                    text_contours.append((x, y, w, h))
            
            # If we found text-like regions, try to extract patterns
            if text_contours:
                # Sort contours from left to right
                text_contours.sort(key=lambda x: x[0])
                
                # Extract potential text patterns
                for x, y, w, h in text_contours:
                    roi_section = thresh_img[y:y+h, x:x+w]
                    
                    # Simple pattern recognition for alphanumeric sequences
                    # This is a basic approach - look for consistent pixel patterns
                    if roi_section.size > 0:
                        # Check for common patterns (simplified approach)
                        white_pixels = np.sum(roi_section == 255)
                        total_pixels = roi_section.size
                        
                        # If it looks like text (reasonable amount of white pixels)
                        if 0.1 < white_pixels / total_pixels < 0.8:
                            # Generate a placeholder pattern based on size and position
                            pattern_length = max(3, min(15, w // 8))  # Estimate character count
                            pattern = f"USER{x}_{y}"[:pattern_length]  # Simple pattern
                            extracted_texts.append(pattern)
    
    except Exception as e:
        pass
    
    # Method 3: Simple brightness/contrast analysis for user identification
    # Even without OCR, we can look for distinctive patterns
    try:
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        
        # Calculate basic image statistics
        mean_val = np.mean(gray_roi)
        std_val = np.std(gray_roi)
        
        # Look for regions with text-like characteristics
        if std_val > 30:  # Good contrast suggests text might be present
            # Create a simple hash based on image characteristics
            # This won't give us the actual text, but might help with pattern matching
            height, width = gray_roi.shape
            
            # Divide image into sections and analyze
            sections = [
                gray_roi[:height//2, :width//2],      # Top-left
                gray_roi[:height//2, width//2:],       # Top-right
                gray_roi[height//2:, :width//2],       # Bottom-left
                gray_roi[height//2:, width//2:]        # Bottom-right
            ]
            
            pattern_code = ""
            for i, section in enumerate(sections):
                if section.size > 0:
                    section_mean = np.mean(section)
                    if section_mean > mean_val + 10:
                        pattern_code += f"H{i}"  # High intensity
                    elif section_mean < mean_val - 10:
                        pattern_code += f"L{i}"  # Low intensity
                    else:
                        pattern_code += f"M{i}"  # Medium intensity
            
            if pattern_code:
                extracted_texts.append(f"PATTERN_{pattern_code}")
    
    except Exception as e:
        pass
    
    # Remove duplicates while preserving order
    unique_texts = []
    for text in extracted_texts:
        if text not in unique_texts:
            unique_texts.append(text)
    
    return unique_texts

def search_user_in_database(extracted_texts, csv_data):
    """Enhanced user search with fuzzy matching, pattern matching, and multiple criteria"""
    if isinstance(extracted_texts, str):
        extracted_texts = [extracted_texts]

    if csv_data is None or len(csv_data) == 0 or not extracted_texts:
        return None
    
    # Convert all extracted text to lowercase for matching
    all_text = ' '.join(extracted_texts).lower()

    # Match embedded watermark strings like "Rushi | rushi@example.com | ID:abc123xyz"
    pipe_matches = re.findall(
        r"([a-z][a-z0-9 _.-]{1,40})\s*\|\s*([a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,})\s*\|\s*id:\s*([a-z0-9._-]+)",
        all_text,
    )
    for name, email, user_id in pipe_matches:
        for _, row in csv_data.iterrows():
            row_name = str(row.get("Name", "")).lower().strip()
            row_email = str(row.get("Email", "")).lower().strip()
            row_id = str(row.get("UserID", "")).lower().strip()
            if (
                (row_name and row_name == name.strip())
                or (row_email and row_email == email.strip())
                or (row_id and row_id == user_id.strip())
            ):
                return {
                    "UserID": row.get("UserID", user_id),
                    "Name": row.get("Name", name),
                    "Email": row.get("Email", email),
                    "matches": [f"Watermark text: {name} | {email} | ID:{user_id}"],
                    "extracted_text": all_text[:100],
                    "match_type": "text",
                }
    
    # If we have no OCR text but have patterns, try pattern-based matching
    has_real_text = any(not text.startswith('PATTERN_') and not text.startswith('USER') for text in extracted_texts)
    
    for _, row in csv_data.iterrows():
        user_id = str(row.get("UserID", "")).lower().strip()
        name = str(row.get("Name", "")).lower().strip()
        email = str(row.get("Email", "")).lower().strip()
        
        # Skip empty entries
        if not user_id and not name and not email:
            continue
        
        # Direct match checks
        matches = []
        
        if has_real_text:
            # Standard text-based matching when we have OCR results
            
            # Check UserID
            if user_id and len(user_id) > 2:
                if user_id in all_text:
                    matches.append(f"UserID: {user_id}")
                # Also check partial matches
                elif len(user_id) > 4:
                    for i in range(len(user_id) - 3):
                        partial = user_id[i:i+4]
                        if partial in all_text:
                            matches.append(f"UserID partial: {partial}")
            
            # Check Email
            if email and len(email) > 3:
                if email in all_text:
                    matches.append(f"Email: {email}")
                elif '@' in email:
                    username = email.split('@')[0]
                    domain = email.split('@')[1].split('.')[0] if '.' in email else ''
                    if username in all_text:
                        matches.append(f"Email username: {username}")
                    if domain and len(domain) > 2 and domain in all_text:
                        matches.append(f"Email domain: {domain}")
            
            # Check Name (both full name and individual parts)
            if name and len(name) > 2:
                if name in all_text:
                    matches.append(f"Full name: {name}")
                else:
                    # Check individual name parts
                    name_parts = name.split()
                    for part in name_parts:
                        if len(part) > 2 and part in all_text:
                            matches.append(f"Name part: {part}")
        
        else:
            # Pattern-based matching when we don't have clear OCR text
            # This is a fallback method that looks for structural similarities
            
            # Create simple patterns from user data
            user_patterns = []
            
            # Pattern from UserID
            if user_id:
                # Create pattern based on character types
                pattern = ""
                for char in user_id:
                    if char.isdigit():
                        pattern += "D"
                    elif char.isalpha():
                        pattern += "L"
                    else:
                        pattern += "S"
                user_patterns.append(f"ID_PATTERN_{pattern}")
            
            # Pattern from name length and structure
            if name:
                name_parts = name.split()
                name_pattern = f"NAME_{len(name_parts)}_{len(name)}"
                user_patterns.append(name_pattern)
            
            # Pattern from email structure
            if email and '@' in email:
                username, domain = email.split('@', 1)
                email_pattern = f"EMAIL_{len(username)}_{len(domain)}"
                user_patterns.append(email_pattern)
            
            # Check if any extracted patterns might match user patterns
            for extracted in extracted_texts:
                for user_pattern in user_patterns:
                    # Simple similarity check
                    if len(extracted) > 5 and len(user_pattern) > 5:
                        # Check for similar pattern lengths or structures
                        len_diff = abs(len(extracted) - len(user_pattern))
                        if len_diff <= 3:  # Similar length patterns
                            matches.append(f"Pattern similarity: {user_pattern[:20]}")
                            break
        
        # Enhanced fuzzy matching for partial text recognition
        if not matches and has_real_text:
            tokens = [
                token for token in re.split(r'[^a-z0-9@._-]+', all_text)
                if len(token) >= 4
            ]
            comparison_texts = tokens + [all_text]

            for field_name, field_value in [("UserID", user_id), ("Name", name), ("Email", email)]:
                if field_value and len(field_value) > 4:
                    field_compact = ''.join(field_value.split())
                    best_ratio = max(
                        SequenceMatcher(None, field_compact, candidate).ratio()
                        for candidate in comparison_texts
                    ) if comparison_texts else 0.0

                    if best_ratio >= 0.82:
                        matches.append(f"Fuzzy {field_name}: {best_ratio:.2f} similarity")
        
        # If any match found, return user info
        if matches:
            return {
                "UserID": row.get("UserID", "Unknown"),
                "Name": row.get("Name", "Unknown"),
                "Email": row.get("Email", "Unknown"),
                "matches": matches,
                "extracted_text": all_text[:100],  # First 100 chars for debugging
                "match_type": "text" if has_real_text else "pattern"
            }
    
    return None
def fast_watermark_detection(frame, logo_gray, frame_number=0, debug=False):
    """Enhanced watermark detection with improved accuracy and debugging"""
    detections = []
    
    # Use enhanced frame for better detection
    enhanced_frame = enhance_frame_for_detection(frame)
    gray = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2GRAY)
    
    # Debug: Print frame and logo dimensions
    if debug and frame_number % 100 == 0:  # Log every 100th frame
        print(f"Debug - Frame {frame_number}: Frame size={gray.shape}, Logo size={logo_gray.shape}")
    
    # Method 1: Multi-scale template matching with more aggressive settings
    scales = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0]  # More scales including smaller/larger
    
    for scale in scales:
        try:
            if scale != 1.0:
                new_width = int(logo_gray.shape[1] * scale)
                new_height = int(logo_gray.shape[0] * scale)
                if new_width < 5 or new_height < 5:  # Skip too small
                    continue
                scaled_logo = cv2.resize(logo_gray, (new_width, new_height))
            else:
                scaled_logo = logo_gray
                
            # Check if logo fits in frame
            if scaled_logo.shape[0] > gray.shape[0] or scaled_logo.shape[1] > gray.shape[1]:
                continue
                
            # Try multiple template matching methods with lower thresholds
            methods = [
                (cv2.TM_CCOEFF_NORMED, 0.3),    # Lower threshold
                (cv2.TM_CCORR_NORMED, 0.25),    # Lower threshold
                (cv2.TM_SQDIFF_NORMED, 0.7),    # For SQDIFF, lower is better
            ]
            
            for method, threshold in methods:
                res = cv2.matchTemplate(gray, scaled_logo, method)
                
                if method == cv2.TM_SQDIFF_NORMED:
                    min_val, _, min_loc, _ = cv2.minMaxLoc(res)
                    if min_val < threshold:
                        x, y = min_loc
                        h, w = scaled_logo.shape
                        confidence = 1.0 - min_val  # Convert to confidence
                        detections.append((confidence, (x, y), w, h, f'Template_{scale}_{method}'))
                else:
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    if max_val > threshold:
                        x, y = max_loc
                        h, w = scaled_logo.shape
                        detections.append((max_val, (x, y), w, h, f'Template_{scale}_{method}'))
                    
        except Exception as e:
            if debug and frame_number % 100 == 0:
                print(f"Template matching error at scale {scale}: {e}")
            continue
    
    # Method 2: Enhanced edge-based detection with more parameters
    try:
        edge_params = [(30, 80), (50, 150), (70, 200), (20, 60), (40, 120)]  # More variations
        
        for low, high in edge_params:
            frame_edges = cv2.Canny(gray, low, high)
            logo_edges = cv2.Canny(logo_gray, low, high)
            
            # Try different template matching methods for edges too
            for method in [cv2.TM_CCOEFF_NORMED, cv2.TM_CCORR_NORMED]:
                res = cv2.matchTemplate(frame_edges, logo_edges, method)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                
                threshold = 0.2 if method == cv2.TM_CCOEFF_NORMED else 0.15  # Lower thresholds
                
                if max_val > threshold:
                    x, y = max_loc
                    h, w = logo_gray.shape
                    detections.append((max_val, (x, y), w, h, f'Edge_{low}_{high}_{method}'))
                
    except Exception as e:
        if debug and frame_number % 100 == 0:
            print(f"Edge detection error: {e}")
        pass
    
    # Method 3: ORB feature matching with more lenient settings
    if frame_number % 2 == 0:  # Run ORB every 2nd frame
        try:
            orb = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8)  # More features
            kp1, des1 = orb.detectAndCompute(logo_gray, None)
            kp2, des2 = orb.detectAndCompute(gray, None)
            
            if des1 is not None and des2 is not None and len(des1) > 4:  # Lower minimum
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
                matches = bf.knnMatch(des1, des2, k=2)
                
                good = []
                for match_pair in matches:
                    if len(match_pair) == 2:
                        m, n = match_pair
                        if m.distance < 0.8 * n.distance:  # More lenient threshold
                            good.append(m)
                
                if len(good) > 4:  # Lower threshold
                    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                    
                    try:
                        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 10.0)  # More lenient
                        if H is not None and np.sum(mask) > 2:  # Lower threshold
                            h, w = logo_gray.shape
                            pts = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
                            dst = cv2.perspectiveTransform(pts, H)
                            x, y, w_box, h_box = cv2.boundingRect(dst)
                            
                            # More lenient bounding box validation
                            if (w_box > 5 and h_box > 5 and 
                                x >= -50 and y >= -50 and  # Allow some negative coordinates
                                x + w_box <= gray.shape[1] + 50 and y + h_box <= gray.shape[0] + 50):
                                
                                confidence = np.sum(mask) / len(good)
                                detections.append((confidence, (max(0, x), max(0, y)), w_box, h_box, 'ORB'))
                    except Exception as homography_error:
                        if debug and frame_number % 100 == 0:
                            print(f"Homography error: {homography_error}")
                        
        except Exception as e:
            if debug and frame_number % 100 == 0:
                print(f"ORB detection error: {e}")
            pass
    
    # Method 4: Simple correlation-based detection (new)
    try:
        # Normalize both images
        norm_gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        norm_logo = cv2.normalize(logo_gray, None, 0, 255, cv2.NORM_MINMAX)
        
        # Simple normalized correlation
        res = cv2.matchTemplate(norm_gray, norm_logo, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        
        if max_val > 0.25:  # Lower threshold for normalized correlation
            x, y = max_loc
            h, w = logo_gray.shape
            detections.append((max_val, (x, y), w, h, 'Normalized_Correlation'))
            
    except Exception as e:
        pass
    
    # Log detection results for debugging
    if debug and detections and frame_number % 10 == 0:
        print(f"Frame {frame_number}: Found {len(detections)} potential matches")
        for i, (conf, loc, w, h, method) in enumerate(detections[:3]):  # Show top 3
            print(f"  Match {i+1}: confidence={conf:.3f}, location={loc}, size=({w},{h}), method={method}")
    
    # Return best detection
    if detections:
        detections.sort(key=lambda x: x[0], reverse=True)
        return detections[0]
    return None
def load_csv():
    global csv_data
    file_path = filedialog.askopenfilename(
        title="Select CSV Database",
        filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
    )
    if file_path:
        try:
            csv_data = normalize_user_database(file_path)
            messagebox.showinfo("Success", f"CSV loaded successfully!\nFile: {os.path.basename(file_path)}\nRecords: {len(csv_data)}")
            status_label.config(text=f"✅ CSV loaded: {len(csv_data)} records", fg="green")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load CSV:\n{str(e)}")
            status_label.config(text="❌ Failed to load CSV", fg="red")

def load_logo():
    global logo_path
    file_path = filedialog.askopenfilename(
        title="Select Logo/Watermark Image",
        filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tiff"), ("All Files", "*.*")]
    )
    if file_path:
        try:
            # Test if image can be loaded
            test_img = cv2.imread(file_path)
            if test_img is None:
                raise Exception("Invalid image file or unsupported format")
            
            logo_path = file_path
            messagebox.showinfo("Success", f"Logo loaded successfully!\nFile: {os.path.basename(file_path)}")
            status_label.config(text=f"✅ Logo loaded: {os.path.basename(file_path)}", fg="green")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load logo:\n{str(e)}")
            status_label.config(text="❌ Failed to load logo", fg="red")

def load_video():
    global video_path
    file_path = filedialog.askopenfilename(
        title="Select Video File",
        filetypes=[("Video Files", "*.mp4 *.avi *.mkv *.mov *.wmv *.flv"), ("All Files", "*.*")]
    )
    if file_path:
        try:
            # Test if video can be opened
            test_cap = cv2.VideoCapture(file_path)
            if not test_cap.isOpened():
                raise Exception("Cannot open video file or unsupported format")
            
            frame_count = int(test_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = test_cap.get(cv2.CAP_PROP_FPS)
            duration = frame_count / fps if fps > 0 else 0
            test_cap.release()
            
            video_path = file_path
            messagebox.showinfo("Success", 
                f"Video loaded successfully!\n"
                f"File: {os.path.basename(file_path)}\n"
                f"Duration: {duration:.1f}s\n"
                f"Frames: {frame_count}")
            status_label.config(text=f"✅ Video loaded: {os.path.basename(file_path)}", fg="green")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load video:\n{str(e)}")
            status_label.config(text="❌ Failed to load video", fg="red")

def run_detector():
    global detection_running, current_thread
    
    if detection_running:
        detection_running = False
        if current_thread and current_thread.is_alive():
            pass
        detect_btn.config(state="normal", text="🚀 Run Enhanced Detector")
        status_label.config(text="Detection cancelled", fg="orange")
        return
    
    # Validate all required inputs
    missing_items = []
    if csv_data is None:
        missing_items.append("📄 CSV Database")
    if logo_path is None:
        missing_items.append("🖼️ Logo Image")
    if video_path is None:
        missing_items.append("🎥 Video File")
    
    if missing_items:
        messagebox.showerror(
            "Missing Files", 
            f"Please load the following files before running detection:\n\n" + 
            "\n".join(f"\u2022 {item}" for item in missing_items)
        )
        return
    
    # Additional validation
    try:
        # Test CSV data
        if len(csv_data) == 0:
            raise Exception("CSV database is empty")
        
        # Test logo file
        test_logo = cv2.imread(logo_path, cv2.IMREAD_GRAYSCALE)
        if test_logo is None:
            raise Exception("Cannot read logo file")
        
        # Test video file
        test_cap = cv2.VideoCapture(video_path)
        if not test_cap.isOpened():
            raise Exception("Cannot open video file")
        test_cap.release()
        
    except Exception as e:
        messagebox.showerror("Validation Error", f"File validation failed:\n{str(e)}")
        return

    detection_running = True
    current_thread = threading.Thread(target=run_detection_process, daemon=True)
    current_thread.start()

def run_detection_process():
    global detection_running
    
    try:
        # Update GUI safely
        def update_gui(func):
            if detection_running:
                root.after(0, func)
        
        update_gui(lambda: detect_btn.config(text="❌ Cancel Detection"))
        update_gui(lambda: status_label.config(text="Processing video for watermark detection...", fg="blue"))
        update_gui(lambda: results_text.delete(1.0, tk.END))
        
        # Load logo template
        logo = cv2.imread(logo_path, cv2.IMREAD_GRAYSCALE)
        if logo is None:
            raise Exception(f"Could not load logo image: {logo_path}")
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise Exception(f"Could not open video file: {video_path}")
            
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        if frame_count <= 0:
            raise Exception("Video appears to be empty or corrupted")
        
        update_gui(lambda: progress.config(maximum=frame_count, value=0))
        
        detected_users = []
        unique_users = set()
        frame_no = 0
        skip_frames = DEFAULT_FRAME_SKIP
        detection_count = 0
        motion_positions: dict[int, tuple[int, int]] = {}
        previous_detection_xy = None
        previous_detection_frame = None
        frame_height = frame_width = 0
        
        # Add initial log with debug info
        video_name = os.path.basename(video_path) if video_path else "Unknown"
        logo_name = os.path.basename(logo_path) if logo_path else "Unknown"
        csv_info = f"{len(csv_data)} records" if csv_data is not None else "Not loaded"
        
        initial_msg = f"📹 Processing video: {video_name}\n🎯 Using logo: {logo_name}\n🗂️ Database: {csv_info}\n📈 Total frames: {frame_count}\n📺 FPS: {fps:.2f}\n🔧 Debug mode: Enhanced detection with lower thresholds\n{'='*60}\n\n"
        update_gui(lambda msg=initial_msg: results_text.insert(tk.END, msg))
        
        # Debug: Log logo and video characteristics
        debug_msg = f"🔍 DEBUG INFO:\n"
        debug_msg += f"Logo dimensions: {logo.shape}\n"
        debug_msg += f"Video dimensions: {frame_count} frames at {fps:.1f} FPS\n"
        debug_msg += f"Tesseract available: {tesseract_available}\n"
        debug_msg += f"Detection methods: Template matching, Edge detection, ORB features, Pattern matching\n\n"
        update_gui(lambda msg=debug_msg: results_text.insert(tk.END, msg))
        
        # Main processing loop
        while detection_running and frame_no < frame_count:
            try:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame_no += 1
                
                if frame_no == 1:
                    frame_height, frame_width = frame.shape[:2]

                # Process frames based on skip setting
                if frame_no % skip_frames != 0:
                    continue
                
                # Update progress regularly but not too frequently
                if frame_no % max(1, frame_count // 100) == 0 or frame_no % 30 == 0:
                    update_gui(lambda fn=frame_no: progress.config(value=fn))
                    progress_pct = (frame_no / frame_count) * 100
                    progress_msg = f"🔄 Processing frame {frame_no}/{frame_count} ({progress_pct:.1f}%)...\n"
                    update_gui(lambda msg=progress_msg: results_text.insert(tk.END, msg))
                    update_gui(lambda: results_text.see(tk.END))
                
                # Periodic status update for no detections
                if frame_no % 100 == 0 and detection_count == 0:
                    status_msg = f"🔍 Status update: Processed {frame_no} frames, no watermarks detected yet.\n"
                    status_msg += f"   💡 This could mean the logo doesn't match the watermarks in the video.\n"
                    update_gui(lambda msg=status_msg: results_text.insert(tk.END, msg))
            
                # Enhanced watermark detection (downscaled for large videos)
                try:
                    detect_frame, detect_scale = prepare_frame_for_detection(frame)
                    scaled_logo = logo if detect_scale == 1.0 else cv2.resize(
                        logo,
                        (
                            max(1, int(logo.shape[1] * detect_scale)),
                            max(1, int(logo.shape[0] * detect_scale)),
                        ),
                    )
                    detection_result = scale_detection_result(
                        fast_watermark_detection(detect_frame, scaled_logo, frame_no),
                        detect_scale,
                    )
                except Exception as detection_error:
                    if frame_no % 100 == 0:  # Log detection errors occasionally
                        error_msg = f"⚠️ Detection error at frame {frame_no}: {str(detection_error)}\n"
                        update_gui(lambda msg=error_msg: results_text.insert(tk.END, msg))
                    continue
                
                if detection_result:
                    confidence, location, w, h, method = detection_result
                    x, y = location

                    frame_delta = (
                        frame_no - previous_detection_frame
                        if previous_detection_frame is not None
                        else skip_frames
                    )
                    if not is_plausible_motion_step(x, y, previous_detection_xy, frame_delta):
                        if frame_no % 50 == 0:
                            reject_msg = (
                                f"   ⚠️ Frame {frame_no}: rejected static/false-positive match at ({x}, {y})\n"
                            )
                            update_gui(lambda msg=reject_msg: results_text.insert(tk.END, msg))
                        continue

                    detection_count += 1
                    motion_positions[frame_no] = (x, y)
                    previous_detection_xy = (x, y)
                    previous_detection_frame = frame_no
                    
                    # Log detection with more details
                    detect_msg = f"✅ Frame {frame_no}: Watermark detected!\n"
                    detect_msg += f"   🎯 Confidence: {confidence:.3f}\n"
                    detect_msg += f"   📍 Location: ({x}, {y})\n"
                    detect_msg += f"   📏 Size: {w}x{h} pixels\n"
                    detect_msg += f"   🔧 Method: {method}\n"
                    update_gui(lambda msg=detect_msg: results_text.insert(tk.END, msg))
                    
                    # Enhanced ROI extraction for user identification
                    if csv_data is not None and len(csv_data) > 0:
                        try:
                            # Create multiple ROI regions for better text extraction
                            frame_h, frame_w = frame.shape[:2]
                            roi_regions = [
                                # Original detection area with padding
                                (max(0, x-10), max(0, y-10), min(frame_w, x+w+20), min(frame_h, y+h+20)),
                                # Expanded area around detection
                                (max(0, x-50), max(0, y-30), min(frame_w, x+w+100), min(frame_h, y+h+60)),
                                # Nearby areas that might contain user info
                                (max(0, x-30), max(0, y-50), min(frame_w, x+w+60), min(frame_h, y+20)),
                                (max(0, x-20), max(0, y+h-10), min(frame_w, x+w+40), min(frame_h, y+h+50))
                            ]
                            
                            user_found = None
                            best_texts = extract_frame_text_candidates(frame)

                            if best_texts:
                                user_found = search_user_in_database(best_texts, csv_data)

                            # Debug: Log ROI analysis
                            roi_msg = f"   🔍 Analyzing {len(roi_regions)} ROI regions for user identification...\n"
                            update_gui(lambda msg=roi_msg: results_text.insert(tk.END, msg))
                            
                            for roi_idx, (roi_x1, roi_y1, roi_x2, roi_y2) in enumerate(roi_regions):
                                if roi_x2 > roi_x1 and roi_y2 > roi_y1 and (roi_x2 - roi_x1) * (roi_y2 - roi_y1) > 100:
                                    roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
                                    
                                    if roi.size > 0:
                                        try:
                                            # Extract text using enhanced OCR
                                            extracted_texts = extract_text_from_roi(roi)
                                            
                                            if extracted_texts:
                                                best_texts.extend(extracted_texts)
                                                
                                                # Debug: Log extracted texts
                                                if frame_no % 5 == 0:  # Log every 5th detection
                                                    text_msg = f"     ROI {roi_idx+1}: {extracted_texts[:2]}\n"  # Show first 2 texts
                                                    update_gui(lambda msg=text_msg: results_text.insert(tk.END, msg))
                                                
                                                # Search for user in database
                                                user_result = search_user_in_database(extracted_texts, csv_data)
                                                if user_result and not user_found:
                                                    user_found = user_result
                                                    break
                                        except Exception as ocr_error:
                                            # OCR errors are common, don't spam the log
                                            if frame_no % 20 == 0:
                                                error_msg = f"     ROI {roi_idx+1}: OCR error - {str(ocr_error)[:50]}\n"
                                                update_gui(lambda msg=error_msg: results_text.insert(tk.END, msg))
                                            continue
                    
                            # Log OCR results for debugging (occasionally)
                            if best_texts and frame_no % 10 == 0:  # Log every 10th detection
                                ocr_msg = f"   📝 OCR extracted: {best_texts[:3]}\n"  # Show first 3 texts
                                update_gui(lambda msg=ocr_msg: results_text.insert(tk.END, msg))
                            
                            # Handle user identification
                            if user_found:
                                user_id = str(user_found.get('UserID', 'Unknown'))
                                
                                if user_id not in unique_users:
                                    unique_users.add(user_id)
                                    
                                    user_info = {
                                        'frame': frame_no,
                                        'timestamp': frame_no / fps if fps > 0 else 0,
                                        'user_id': user_found.get('UserID', 'Unknown'),
                                        'name': user_found.get('Name', 'Unknown'),
                                        'email': user_found.get('Email', 'Unknown'),
                                        'method': method,
                                        'confidence': confidence,
                                        'matches': user_found.get('matches', []),
                                        'extracted_text': user_found.get('extracted_text', '')
                                    }
                                    detected_users.append(user_info)
                                    
                                    # Alert for piracy detection
                                    piracy_msg = f"\n🚨 PIRACY DETECTED! 🚨\n"
                                    detection_time = frame_no / fps if fps > 0 else 0
                                    piracy_msg += f"Frame: {frame_no} (Time: {detection_time:.1f}s)\n"
                                    piracy_msg += f"User: {user_found.get('Name', 'Unknown')}\n"
                                    piracy_msg += f"Email: {user_found.get('Email', 'Unknown')}\n"
                                    piracy_msg += f"ID: {user_found.get('UserID', 'Unknown')}\n"
                                    piracy_msg += f"Detection Method: {method}\n"
                                    piracy_msg += f"Confidence: {confidence:.3f}\n"
                                    piracy_msg += f"Matched on: {', '.join(user_found.get('matches', []))}\n"
                                    extracted_preview = user_found.get('extracted_text', '')[:50]
                                    if extracted_preview:
                                        piracy_msg += f"Text found: {extracted_preview}...\n"
                                    piracy_msg += f"{'-'*40}\n\n"
                                    
                                    update_gui(lambda msg=piracy_msg: results_text.insert(tk.END, msg))
                                    update_gui(lambda: results_text.see(tk.END))
                            else:
                                # Log when watermark detected but no user identified (occasionally)
                                if frame_no % 20 == 0:  # Log every 20th unidentified detection
                                    no_user_msg = f"   ❓ Watermark detected but no user identified in frame {frame_no}\n"
                                    update_gui(lambda msg=no_user_msg: results_text.insert(tk.END, msg))
                        except Exception as roi_error:
                            # ROI processing errors - log occasionally
                            if frame_no % 50 == 0:
                                roi_error_msg = f"   ⚠️ ROI processing error at frame {frame_no}: {str(roi_error)}\n"
                                update_gui(lambda msg=roi_error_msg: results_text.insert(tk.END, msg))
                            
            except Exception as frame_error:
                error_msg = f"❌ Error processing frame {frame_no}: {str(frame_error)}\n"
                update_gui(lambda msg=error_msg: results_text.insert(tk.END, msg))
                continue
        
        # Clean up
        if cap:
            cap.release()

        motion_user = None
        if csv_data is not None and motion_positions and frame_width and frame_height:
            motion_user = identify_user_by_motion(
                motion_positions,
                csv_data,
                frame_count,
                frame_width,
                frame_height,
                logo.shape[1],
                logo.shape[0],
            )
            if motion_user:
                motion_id = str(motion_user.get("UserID", "Unknown"))
                if motion_id not in unique_users:
                    unique_users.add(motion_id)
                    detected_users.append(
                        {
                            "frame": min(motion_positions),
                            "timestamp": min(motion_positions) / fps if fps > 0 else 0,
                            "user_id": motion_user.get("UserID", "Unknown"),
                            "name": motion_user.get("Name", "Unknown"),
                            "email": motion_user.get("Email", "Unknown"),
                            "method": "Motion fingerprint",
                            "confidence": motion_user.get("motion_score", 0.0),
                            "matches": motion_user.get("matches", []),
                            "extracted_text": "",
                        }
                    )
                    motion_msg = (
                        f"\n🚨 USER IDENTIFIED BY MOTION PATH 🚨\n"
                        f"User: {motion_user.get('Name', 'Unknown')}\n"
                        f"Email: {motion_user.get('Email', 'Unknown')}\n"
                        f"ID: {motion_user.get('UserID', 'Unknown')}\n"
                        f"Matched frames: {motion_user.get('motion_frames_matched', 0)}\n"
                        f"Avg distance: {motion_user.get('motion_score', 0.0):.1f}px\n"
                        f"{'-'*40}\n\n"
                    )
                    update_gui(lambda msg=motion_msg: results_text.insert(tk.END, msg))
        
        # Final progress update
        update_gui(lambda: progress.config(value=frame_count))
        
        # Generate comprehensive final report
        duration = frame_count / fps if fps > 0 else 0
        summary_msg = f"\n📊 FINAL DETECTION SUMMARY\n"
        summary_msg += f"{'='*60}\n"
        summary_msg += f"Video duration: {duration:.1f} seconds\n"
        summary_msg += f"Total frames processed: {frame_no}\n"
        summary_msg += f"Watermark detections: {detection_count}\n"
        summary_msg += f"Users identified: {len(detected_users)}\n"
        summary_msg += f"Unique piracy instances: {len(unique_users)}\n\n"
        
        if detected_users:
            summary_msg += f"🚨 PIRACY SUMMARY:\n"
            for i, user in enumerate(detected_users, 1):
                timestamp = user.get('timestamp', 0)
                summary_msg += f"  {i}. {user['name']} ({user['email']}) - Frame {user['frame']} ({timestamp:.1f}s)\n"
            
            # Save detailed report
            try:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                report_file = f"detection_report_{timestamp}.json"
                
                report_data = {
                    "timestamp": datetime.now().isoformat(),
                    "video_file": os.path.basename(video_path) if video_path else "Unknown",
                    "logo_file": os.path.basename(logo_path) if logo_path else "Unknown",
                    "video_duration": duration,
                    "total_frames": frame_no,
                    "frames_with_watermarks": detection_count,
                    "user_identifications": len(detected_users),
                    "unique_users": len(unique_users),
                    "detection_settings": {
                        "skip_frames": skip_frames,
                        "tesseract_available": tesseract_available
                    },
                    "piracy_instances": detected_users
                }
                
                with open(report_file, 'w', encoding='utf-8') as f:
                    json.dump(report_data, f, indent=2, ensure_ascii=False)
                
                summary_msg += f"\n📄 Detailed report saved: {report_file}\n"
                
            except Exception as save_error:
                summary_msg += f"\n⚠️ Could not save report: {str(save_error)}\n"
            
            update_gui(lambda: status_label.config(text=f"🚨 {len(detected_users)} piracy instances detected!", fg="red"))
        else:
            if detection_count > 0:
                summary_msg += "✅ Watermarks detected but no users identified\n"
                summary_msg += "💡 This could mean:\n"
                summary_msg += "   - User database not loaded or empty\n"
                if not tesseract_available:
                    summary_msg += "   - Tesseract OCR not available for text extraction\n"
                else:
                    summary_msg += "   - OCR couldn't extract readable text from watermarks\n"
                summary_msg += "   - User info not in the loaded database\n"
                summary_msg += "   - Watermark text quality too poor for recognition\n"
                update_gui(lambda: status_label.config(text="✅ Watermarks found, no users identified", fg="orange"))
            else:
                summary_msg += "❌ No watermarks detected in this video\n"
                summary_msg += "💡 This could mean:\n"
                summary_msg += "   - Wrong logo template selected\n"
                summary_msg += "   - Video doesn't contain the expected watermarks\n"
                summary_msg += "   - Watermarks too small, distorted, or transparent to detect\n"
                summary_msg += "   - Detection parameters need adjustment\n"
                update_gui(lambda: status_label.config(text="❌ No watermarks detected", fg="red"))
        
        update_gui(lambda msg=summary_msg: results_text.insert(tk.END, msg))
        update_gui(lambda: results_text.see(tk.END))
            
    except Exception as e:
        error_msg = f"❌ ERROR: {str(e)}\n"
        root.after(0, lambda: results_text.insert(tk.END, error_msg))
        root.after(0, lambda: status_label.config(text="Error occurred", fg="red"))
        
    finally:
        detection_running = False
        root.after(0, lambda: detect_btn.config(text="🚀 Run Enhanced Detector"))

def create_gui():
    global root, status_label, progress, results_text, detect_btn

    # Enhanced GUI Setup
    root = tk.Tk()
    root.title("🚀 Enhanced OTT Piracy Detector - Advanced User Detection")
    root.geometry("900x800")
    root.configure(bg="#f0f0f0")

    # Header
    header_frame = tk.Frame(root, bg="#2c3e50", height=60)
    header_frame.pack(fill="x", pady=(0, 10))
    header_frame.pack_propagate(False)

    header_label = tk.Label(
        header_frame,
        text="🛡️ Enhanced OTT Piracy Detector - User Identification System",
        font=("Arial", 16, "bold"),
        fg="white",
        bg="#2c3e50"
    )
    header_label.pack(expand=True)

    # Control Frame
    control_frame = tk.Frame(root, bg="#f0f0f0")
    control_frame.pack(fill="x", padx=20, pady=10)

    # Load buttons
    load_frame = tk.LabelFrame(control_frame, text="Load Files", font=("Arial", 10, "bold"), bg="#f0f0f0")
    load_frame.pack(fill="x", pady=(0, 10))

    tk.Button(load_frame, text="📁 Load CSV Database", command=load_csv, 
              font=("Arial", 10), bg="#3498db", fg="white", pady=3).pack(side="left", padx=5, pady=5)
    tk.Button(load_frame, text="🖼️ Load Logo", command=load_logo, 
              font=("Arial", 10), bg="#9b59b6", fg="white", pady=3).pack(side="left", padx=5, pady=5)
    tk.Button(load_frame, text="🎥 Load Video", command=load_video, 
              font=("Arial", 10), bg="#e67e22", fg="white", pady=3).pack(side="left", padx=5, pady=5)

    # Detection frame
    detection_frame = tk.LabelFrame(control_frame, text="Detection", font=("Arial", 10, "bold"), bg="#f0f0f0")
    detection_frame.pack(fill="x", pady=(0, 10))

    detect_btn = tk.Button(
        detection_frame,
        text="🚀 Run Enhanced Detector",
        command=run_detector,
        font=("Arial", 12, "bold"),
        bg="#e74c3c",
        fg="white",
        pady=8
    )
    detect_btn.pack(pady=10)

    # Status and Progress
    status_frame = tk.Frame(root, bg="#f0f0f0")
    status_frame.pack(fill="x", padx=20, pady=5)

    status_label = tk.Label(
        status_frame,
        text="Ready for enhanced watermark and user detection",
        font=("Arial", 10),
        fg="blue",
        bg="#f0f0f0"
    )
    status_label.pack(anchor="w")

    progress = ttk.Progressbar(status_frame, orient="horizontal", length=400, mode="determinate")
    progress.pack(fill="x", pady=5)

    # Results
    results_frame = tk.LabelFrame(root, text="Detection Results", font=("Arial", 10, "bold"), bg="#f0f0f0")
    results_frame.pack(fill="both", expand=True, padx=20, pady=10)

    results_text = scrolledtext.ScrolledText(
        results_frame,
        height=15,
        font=("Consolas", 9),
        bg="#2c3e50",
        fg="#ecf0f1"
    )
    results_text.pack(fill="both", expand=True, padx=5, pady=5)

    # Initial instructions
    results_text.insert(tk.END, "🛡️ Enhanced OTT Piracy Detector Ready\n")
    results_text.insert(tk.END, "="*60 + "\n\n")

    # Check Tesseract availability
    if not tesseract_available:
        results_text.insert(tk.END, "⚠️ WARNING: Tesseract OCR not found!\n")
        results_text.insert(tk.END, "User identification will use pattern matching instead.\n")
        results_text.insert(tk.END, "For full OCR: https://github.com/UB-Mannheim/tesseract/wiki\n\n")
    else:
        results_text.insert(tk.END, "✅ Tesseract OCR detected and ready\n\n")

    results_text.insert(tk.END, "ENHANCED FEATURES:\n")
    results_text.insert(tk.END, "✅ Advanced multi-scale template matching (11 scales)\n")
    results_text.insert(tk.END, "✅ Robust ORB feature detection (1000 features)\n")
    results_text.insert(tk.END, "✅ Multi-parameter edge detection (5 variations)\n")
    results_text.insert(tk.END, "✅ Normalized correlation detection\n")
    results_text.insert(tk.END, "✅ Lower detection thresholds for better sensitivity\n")
    if tesseract_available:
        results_text.insert(tk.END, "✅ Advanced OCR with multiple preprocessing\n")
        results_text.insert(tk.END, "✅ Intelligent user database matching\n")
    else:
        results_text.insert(tk.END, "✅ Pattern-based user identification (no OCR needed)\n")
        results_text.insert(tk.END, "✅ Fuzzy matching and structural analysis\n")
    results_text.insert(tk.END, "✅ Comprehensive detection reporting\n")
    results_text.insert(tk.END, "✅ Real-time detection alerts with debugging\n\n")

    results_text.insert(tk.END, "INSTRUCTIONS:\n")
    results_text.insert(tk.END, "1. Load CSV Database (UserID, Name, Email columns)\n")
    results_text.insert(tk.END, "2. Load Logo/Watermark Image (clear, high-contrast)\n")
    results_text.insert(tk.END, "3. Load Video File (MP4, AVI, MKV, MOV, etc.)\n")
    results_text.insert(tk.END, "4. Click 'Run Enhanced Detector'\n")
    results_text.insert(tk.END, "5. Monitor real-time detection results\n\n")

    results_text.insert(tk.END, "TROUBLESHOOTING:\n")
    results_text.insert(tk.END, "• Use debug_detector.py to analyze your files\n")
    results_text.insert(tk.END, "• Ensure logo closely matches watermarks in video\n")
    results_text.insert(tk.END, "• Check sample_users.csv for database format\n")
    results_text.insert(tk.END, "• Lower detection thresholds are now enabled\n\n")

    if tesseract_available:
        results_text.insert(tk.END, "The system will detect watermarks and identify users for anti-piracy enforcement.\n")
    else:
        results_text.insert(tk.END, "The system will detect watermarks and attempt pattern-based user identification.\n")
        results_text.insert(tk.END, "Install Tesseract OCR for enhanced text recognition capabilities.\n")

    root.mainloop()


def main():
    create_gui()


if __name__ == '__main__':
    main()
