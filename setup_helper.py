#!/usr/bin/env python3
import sitecustomize  # noqa: F401
"""
Tesseract OCR Installation Helper
Helps users install and configure Tesseract OCR for the piracy detection system
"""

import os
import sys
import subprocess
import urllib.request
import webbrowser

def check_tesseract():
    """Check if Tesseract is already installed"""
    try:
        import pytesseract
        import numpy as np
        
        # Test paths
        paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            r"C:\Tesseract-OCR\tesseract.exe",
            "tesseract"
        ]
        
        for path in paths:
            try:
                pytesseract.pytesseract.tesseract_cmd = path
                test_img = np.ones((50, 100), dtype=np.uint8) * 255
                result = pytesseract.image_to_string(test_img)
                print(f"✅ Tesseract found and working at: {path}")
                return True, path
            except:
                continue
        
        return False, None
        
    except ImportError:
        print("❌ pytesseract module not installed")
        return False, None

def install_instructions():
    """Provide installation instructions"""
    print("\n🔧 TESSERACT OCR INSTALLATION GUIDE")
    print("=" * 50)
    
    print("\n📥 DOWNLOAD TESSERACT:")
    print("1. Go to: https://github.com/UB-Mannheim/tesseract/wiki")
    print("2. Download the Windows installer")
    print("3. Choose the latest version (recommended)")
    
    print("\n💾 INSTALLATION:")
    print("1. Run the downloaded installer")
    print("2. Install to: C:\\Program Files\\Tesseract-OCR\\")
    print("3. Make sure to add to PATH when prompted")
    
    print("\n🔍 VERIFICATION:")
    print("1. Open Command Prompt")
    print("2. Type: tesseract --version")
    print("3. Should show version information")
    
    print("\n🚀 AFTER INSTALLATION:")
    print("1. Restart this script")
    print("2. Run the piracy detector")
    print("3. OCR features will be available")
    
    # Ask if user wants to open download page
    try:
        choice = input("\n❓ Open download page in browser? (y/n): ").lower()
        if choice in ['y', 'yes']:
            webbrowser.open("https://github.com/UB-Mannheim/tesseract/wiki")
            print("🌐 Browser opened to download page")
    except:
        pass

def check_dependencies():
    """Check if required Python packages are installed"""
    print("\n📦 Checking Python Dependencies...")
    
    required = ['cv2', 'numpy', 'pandas', 'pytesseract', 'PIL']
    missing = []
    
    for package in required:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'PIL':
                from PIL import Image
            else:
                __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing.append(package)
    
    if missing:
        print(f"\n🔧 Missing packages: {missing}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    return True

def test_video_support():
    """Test video codec support"""
    print("\n🎥 Testing Video Support...")
    try:
        import cv2
        # Test if OpenCV can create a VideoCapture object
        cap = cv2.VideoCapture()
        if cap is not None:
            print("✅ OpenCV video support available")
            cap.release()
            return True
        else:
            print("❌ OpenCV video support issues")
            return False
    except Exception as e:
        print(f"❌ Video support error: {e}")
        return False

def main():
    """Main installation checker"""
    print("🛡️ Enhanced OTT Piracy Detector - Setup Helper")
    print("=" * 55)
    
    # Check Python dependencies
    deps_ok = check_dependencies()
    
    # Test video support
    video_ok = test_video_support()
    
    if not deps_ok:
        print("\n❌ Please install missing Python packages first!")
        print("Run: pip install -r requirements.txt")
        return
    
    # Check Tesseract
    tesseract_ok, path = check_tesseract()
    
    print("\n📈 SYSTEM STATUS:")
    print(f"✅ Python Dependencies: {'OK' if deps_ok else 'MISSING'}")
    print(f"✅ Video Support: {'OK' if video_ok else 'ISSUES'}")
    print(f"{'✅' if tesseract_ok else '⚠️'} Tesseract OCR: {'OK' if tesseract_ok else 'NOT FOUND'}")
    
    if deps_ok and video_ok and tesseract_ok:
        print(f"\n🎉 ALL SYSTEMS READY!")
        print(f"Tesseract location: {path}")
        print("\n🚀 You can now run: python gui_detector_.py")
        print("\n📁 Sample files provided:")
        print("   - sample_users.csv (example user database)")
        print("   - run_detector.bat (easy launcher)")
    else:
        print("\n⚠️ SETUP INCOMPLETE")
        if not tesseract_ok:
            print("\n💡 The detector will work for watermark detection only.")
            print("Install Tesseract for user identification features.")
            install_instructions()
        if not video_ok:
            print("\n💡 Video codec issues detected.")
            print("You may need to install additional video codecs.")

if __name__ == "__main__":
    main()