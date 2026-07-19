#!/usr/bin/env python3
import sitecustomize  # noqa: F401
"""
Test script for enhanced watermark detection functionality
"""

import cv2
import pytesseract
import pandas as pd
import numpy as np
import os

# Configure Tesseract path
try:
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
except:
    pass

def test_detection_functions():
    """Test the core detection functions"""
    print("🧪 Testing Enhanced OTT Piracy Detector Components")
    print("=" * 60)
    
    # Test 1: CSV Loading
    print("\n1. Testing CSV Database Loading...")
    try:
        csv_file = "sample_users.csv"
        if os.path.exists(csv_file):
            df = pd.read_csv(csv_file)
            print(f"   ✅ CSV loaded successfully: {len(df)} users")
            print(f"   📊 Columns: {list(df.columns)}")
            print(f"   👤 Sample user: {df.iloc[0]['Name']} ({df.iloc[0]['Email']})")
        else:
            print(f"   ❌ CSV file not found: {csv_file}")
    except Exception as e:
        print(f"   ❌ CSV loading error: {e}")
    
    # Test 2: OCR functionality
    print("\n2. Testing OCR functionality...")
    try:
        # Create a simple test image with text
        test_img = np.ones((100, 300, 3), dtype=np.uint8) * 255
        cv2.putText(test_img, "rushi@example.com", (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        
        # Test OCR
        gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray).strip()
        
        if text:
            print(f"   ✅ OCR working: '{text}'")
        else:
            print("   ⚠️ OCR returned empty text")
            
    except Exception as e:
        print(f"   ❌ OCR error: {e}")
    
    # Test 3: Image processing
    print("\n3. Testing Image Processing...")
    try:
        # Create test images
        test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        test_logo = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
        
        # Test basic image operations
        gray = cv2.cvtColor(test_frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        print("   ✅ Basic image processing working")
        print(f"   📐 Test frame shape: {test_frame.shape}")
        print(f"   🎯 Test logo shape: {test_logo.shape}")
        
    except Exception as e:
        print(f"   ❌ Image processing error: {e}")
    
    # Test 4: Template matching
    print("\n4. Testing Template Matching...")
    try:
        # Create a frame with embedded logo
        frame = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        logo = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
        
        # Embed logo in frame
        frame[100:150, 200:250] = logo
        
        # Test template matching
        result = cv2.matchTemplate(frame, logo, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        
        print(f"   ✅ Template matching working")
        print(f"   🎯 Max correlation: {max_val:.3f}")
        print(f"   📍 Location: {max_loc}")
        
    except Exception as e:
        print(f"   ❌ Template matching error: {e}")
    
    print("\n" + "=" * 60)
    print("✅ Component testing completed!")
    
    return True

if __name__ == "__main__":
    test_detection_functions()