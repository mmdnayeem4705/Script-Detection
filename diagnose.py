#!/usr/bin/env python
"""
Diagnostic Script - Check what's installed
Helps troubleshoot dependency issues
"""

import sys
import subprocess
from pathlib import Path


def check_python():
    """Check Python version"""
    version = sys.version_info
    print(f"\n✓ Python: {version.major}.{version.minor}.{version.micro}")
    print(f"  Executable: {sys.executable}")
    return version >= (3, 8)


def check_package(module_name, package_name=None):
    """Check if a package is installed"""
    if package_name is None:
        package_name = module_name
    
    try:
        __import__(module_name)
        print(f"✓ {package_name}")
        return True
    except ImportError:
        print(f"✗ {package_name} (NOT INSTALLED)")
        return False


def check_file(filepath):
    """Check if a file exists"""
    if Path(filepath).exists():
        print(f"✓ {filepath}")
        return True
    else:
        print(f"✗ {filepath} (NOT FOUND)")
        return False


def main():
    """Main diagnostic function"""
    print("\n" + "="*80)
    print("HYBRID MODEL - DIAGNOSTIC SCRIPT".center(80))
    print("="*80)
    
    # Check Python
    print("\n[PYTHON]")
    python_ok = check_python()
    
    if not python_ok:
        print("\n⚠️  Python 3.8+ required!")
        return
    
    # Check core packages
    print("\n[CORE PACKAGES]")
    packages = [
        ("tensorflow", "TensorFlow"),
        ("sklearn", "scikit-learn"),
        ("pandas", "pandas"),
        ("numpy", "NumPy"),
        ("flask", "Flask"),
        ("easyocr", "EasyOCR"),
        ("cv2", "OpenCV"),
        ("PIL", "Pillow"),
    ]
    
    installed = {}
    for module, name in packages:
        installed[name] = check_package(module, name)
    
    # Check files
    print("\n[FILES]")
    files = [
        "hybrid_model.py",
        "train_hybrid_model.py",
        "use_hybrid_model.py",
        "app_hybrid.py",
        "requirements_hybrid.txt",
        "PhDIndic_11",
    ]
    
    files_ok = {}
    for f in files:
        files_ok[f] = check_file(f)
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY".center(80))
    print("="*80)
    
    core_packages = ["TensorFlow", "scikit-learn", "pandas", "NumPy", "Flask"]
    core_ok = all(installed.get(p, False) for p in core_packages)
    
    ocr_packages = ["EasyOCR", "OpenCV", "Pillow"]
    ocr_ok = all(installed.get(p, False) for p in ocr_packages)
    
    files_required = ["hybrid_model.py", "train_hybrid_model.py", "requirements_hybrid.txt"]
    files_ok_status = all(files_ok.get(f, False) for f in files_required)
    
    print(f"\n✓ Python: OK" if python_ok else "\n✗ Python: MISSING")
    print(f"{'✓' if core_ok else '✗'} Core ML Packages: {'OK' if core_ok else 'MISSING'}")
    print(f"{'✓' if ocr_ok else '✗'} OCR Packages: {'OK' if ocr_ok else 'MISSING'}")
    print(f"{'✓' if files_ok_status else '✗'} Required Files: {'OK' if files_ok_status else 'MISSING'}")
    
    # Recommendations
    print("\n" + "="*80)
    if not (python_ok and core_ok and files_ok_status):
        print("RECOMMENDATIONS".center(80))
        print("="*80)
        
        if not python_ok:
            print("\n1. Install Python 3.8+")
            print("   https://www.python.org/downloads/")
        
        if not core_ok:
            print("\n2. Install missing packages:")
            missing = [p for p, ok in installed.items() if not ok and p in core_packages]
            if missing:
                print("   python -m pip install -r requirements_hybrid.txt")
        
        if not files_ok_status:
            print("\n3. Make sure you're in the correct directory:")
            print(f"   Current: {Path.cwd()}")
            print("   Required: Script_detection/")
    else:
        print("STATUS".center(80))
        print("="*80)
        print("\n✅ All requirements met! You can now:")
        print("   1. python train_hybrid_model.py")
        print("   2. python use_hybrid_model.py demo")
        print("   3. python app_hybrid.py")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
