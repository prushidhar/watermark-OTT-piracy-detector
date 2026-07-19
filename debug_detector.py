#!/usr/bin/env python3
import sitecustomize  # noqa: F401
"""
Debug script for watermark detection issues
Helps identify why detection might not be working
"""

import cv2
import numpy as np
import os
import sys

def analyze_logo(logo_path):
    """Analyze logo file for detection issues"""
    print(f"🔍 Analyzing logo: {logo_path}")
    print("=" * 50)
    
    if not os.path.exists(logo_path):
        print("❌ Logo file not found!")
        return False
    
    # Load logo
    logo_color = cv2.imread(logo_path)
    if logo_color is None:
        print("❌ Cannot read logo file - invalid format or corrupted")
        return False
    
    logo_gray = cv2.cvtColor(logo_color, cv2.COLOR_BGR2GRAY)
    
    # Basic analysis
    height, width = logo_gray.shape
    print(f"✅ Logo loaded successfully")
    print(f"   Dimensions: {width} x {height} pixels")
    print(f"   Color: {'Color' if len(logo_color.shape) == 3 else 'Grayscale'}")
    
    # Analyze image characteristics
    mean_brightness = np.mean(logo_gray)
    std_dev = np.std(logo_gray)
    min_val, max_val = np.min(logo_gray), np.max(logo_gray)
    
    print(f"   Brightness: {mean_brightness:.1f} (0=black, 255=white)")
    print(f"   Contrast: {std_dev:.1f} (higher=more contrast)")
    print(f"   Range: {min_val} to {max_val}")
    
    # Quality assessment
    print(f"\n📊 Quality Assessment:")
    if width < 20 or height < 20:
        print("⚠️  Logo very small - may be hard to detect")
    elif width > 500 or height > 500:
        print("⚠️  Logo very large - detection will be slow")
    else:
        print("✅ Logo size appropriate for detection")
    
    if std_dev < 20:
        print("⚠️  Low contrast - logo may blend with background")
    else:
        print("✅ Good contrast for detection")
    
    # Edge analysis
    edges = cv2.Canny(logo_gray, 50, 150)
    edge_pixels = np.sum(edges > 0)
    edge_ratio = edge_pixels / (width * height)
    
    print(f"   Edge density: {edge_ratio:.3f}")
    if edge_ratio < 0.05:
        print("⚠️  Few edges detected - logo might be too simple")
    else:
        print("✅ Good edge structure for detection")
    
    return True

def analyze_video(video_path):
    """Analyze video file for detection issues"""
    print(f"\n🎥 Analyzing video: {video_path}")
    print("=" * 50)
    
    if not os.path.exists(video_path):
        print("❌ Video file not found!")
        return False
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Cannot open video file - invalid format or corrupted")
        return False
    
    # Get video properties
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    
    print(f"✅ Video loaded successfully")
    print(f"   Dimensions: {width} x {height} pixels")
    print(f"   Duration: {duration:.1f} seconds")
    print(f"   Frames: {frame_count}")
    print(f"   FPS: {fps:.1f}")
    
    # Analyze a few sample frames
    print(f"\n📊 Sample Frame Analysis:")
    sample_frames = [0, frame_count//4, frame_count//2, frame_count*3//4, frame_count-1]
    
    for i, frame_idx in enumerate(sample_frames):
        if frame_idx >= frame_count:
            continue
            
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_brightness = np.mean(gray)
            std_dev = np.std(gray)
            
            print(f"   Frame {frame_idx}: brightness={mean_brightness:.1f}, contrast={std_dev:.1f}")
        else:
            print(f"   Frame {frame_idx}: ❌ Could not read")
    
    cap.release()
    return True

def test_detection_methods(logo_path, video_path):
    """Test different detection methods on first frame"""
    print(f"\n🧪 Testing Detection Methods")
    print("=" * 50)
    
    # Load logo and video
    logo = cv2.imread(logo_path, cv2.IMREAD_GRAYSCALE)
    cap = cv2.VideoCapture(video_path)
    
    if logo is None or not cap.isOpened():
        print("❌ Cannot load files for testing")
        return
    
    # Get first frame
    ret, frame = cap.read()
    if not ret:
        print("❌ Cannot read first frame")
        cap.release()
        return
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    print(f"Logo size: {logo.shape}")
    print(f"Frame size: {gray.shape}")
    
    # Test 1: Direct template matching
    print(f"\n🔬 Test 1: Template Matching")
    try:
        res = cv2.matchTemplate(gray, logo, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        print(f"   Best match confidence: {max_val:.3f}")
        print(f"   Location: {max_loc}")
        
        if max_val > 0.3:
            print("   ✅ Strong match found!")
        elif max_val > 0.1:
            print("   ⚠️  Weak match - might need threshold adjustment")
        else:
            print("   ❌ No significant match")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # Test 2: Multi-scale template matching
    print(f"\n🔬 Test 2: Multi-scale Template Matching")
    scales = [0.5, 0.7, 1.0, 1.5, 2.0]
    best_scale_match = 0
    best_scale = 1.0
    
    for scale in scales:
        try:
            if scale != 1.0:
                new_width = int(logo.shape[1] * scale)
                new_height = int(logo.shape[0] * scale)
                if new_width < 5 or new_height < 5:
                    continue
                scaled_logo = cv2.resize(logo, (new_width, new_height))
            else:
                scaled_logo = logo
            
            if scaled_logo.shape[0] > gray.shape[0] or scaled_logo.shape[1] > gray.shape[1]:
                continue
            
            res = cv2.matchTemplate(gray, scaled_logo, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            
            print(f"   Scale {scale}: confidence={max_val:.3f}")
            
            if max_val > best_scale_match:
                best_scale_match = max_val
                best_scale = scale
                
        except Exception as e:
            print(f"   Scale {scale}: Error - {e}")
    
    print(f"   Best scale: {best_scale} with confidence {best_scale_match:.3f}")
    
    # Test 3: Edge-based detection
    print(f"\n🔬 Test 3: Edge-based Detection")
    try:
        frame_edges = cv2.Canny(gray, 50, 150)
        logo_edges = cv2.Canny(logo, 50, 150)
        
        res = cv2.matchTemplate(frame_edges, logo_edges, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        
        print(f"   Edge match confidence: {max_val:.3f}")
        
        if max_val > 0.2:
            print("   ✅ Edge-based detection successful!")
        else:
            print("   ❌ Edge-based detection failed")
            
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # Test 4: ORB feature detection
    print(f"\n🔬 Test 4: ORB Feature Matching")
    try:
        orb = cv2.ORB_create(nfeatures=500)
        kp1, des1 = orb.detectAndCompute(logo, None)
        kp2, des2 = orb.detectAndCompute(gray, None)
        
        print(f"   Logo keypoints: {len(kp1) if kp1 else 0}")
        print(f"   Frame keypoints: {len(kp2) if kp2 else 0}")
        
        if des1 is not None and des2 is not None and len(des1) > 4:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = bf.knnMatch(des1, des2, k=2)
            
            good = []
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.75 * n.distance:
                        good.append(m)
            
            print(f"   Good matches: {len(good)}")
            
            if len(good) > 4:
                print("   ✅ ORB feature matching successful!")
            else:
                print("   ❌ Insufficient ORB matches")
        else:
            print("   ❌ No descriptors found")
            
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    cap.release()

def main():
    """Main debug function"""
    print("🛡️ Watermark Detection Debug Tool")
    print("=" * 50)
    
    # Get file paths
    logo_path = input("Enter logo file path (or press Enter for default): ").strip()
    if not logo_path:
        logo_path = "ott_logo.png"
    
    video_path = input("Enter video file path (or press Enter for default): ").strip()
    if not video_path:
        video_path = "input_video.mp4"
    
    print()
    
    # Analyze files
    logo_ok = analyze_logo(logo_path)
    video_ok = analyze_video(video_path)
    
    # Test detection if both files are OK
    if logo_ok and video_ok:
        test_detection_methods(logo_path, video_path)
    
    print(f"\n💡 RECOMMENDATIONS:")
    print("=" * 50)
    
    if not logo_ok:
        print("❌ Fix logo file issues first")
    elif not video_ok:
        print("❌ Fix video file issues first")
    else:
        print("✅ Files appear to be valid")
        print("💡 If detection still fails, try:")
        print("   - Lower detection thresholds in gui_detector_.py")
        print("   - Use a clearer, higher-contrast logo")
        print("   - Ensure watermarks are visible in the video")
        print("   - Check that logo matches the watermarks in the video")

if __name__ == "__main__":
    main()
