#!/usr/bin/env python
"""
HYBRID MODEL - Installation Script
Installs all required dependencies for the hybrid model system
"""

import subprocess
import sys
import os


def print_section(title):
    """Print a formatted section header"""
    print("\n" + "="*80)
    print(title.center(80))
    print("="*80 + "\n")


def run_command(cmd, description):
    """Run a command and report status"""
    print(f"[*] {description}...")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, shell=True)
        if result.returncode == 0:
            print(f"✓ {description} successful")
            return True
        else:
            print(f"✗ {description} failed")
            if result.stderr:
                print(f"  Error: {result.stderr[:200]}")
            return False
    except Exception as e:
        print(f"✗ {description} error: {e}")
        return False


def main():
    """Main installation function"""
    print_section("HYBRID MODEL - INSTALLATION SCRIPT")
    
    # Check Python version
    print("[1/4] Checking Python installation...")
    try:
        version_info = sys.version_info
        print(f"✓ Python {version_info.major}.{version_info.minor}.{version_info.micro} found")
        
        if version_info < (3, 8):
            print("✗ ERROR: Python 3.8+ required!")
            print("  Please install Python 3.8 or higher")
            sys.exit(1)
    except Exception as e:
        print(f"✗ ERROR: {e}")
        sys.exit(1)
    
    # Upgrade pip
    print("\n[2/4] Upgrading pip...")
    if run_command(
        f"{sys.executable} -m pip install --upgrade pip setuptools wheel",
        "Pip upgrade"
    ):
        pass  # Success
    else:
        print("  (Continuing anyway...)")
    
    # Install requirements
    print("\n[3/4] Installing dependencies from requirements_hybrid.txt...")
    if not os.path.exists("requirements_hybrid.txt"):
        print("✗ ERROR: requirements_hybrid.txt not found!")
        print("  Make sure you're in the Script_detection directory")
        sys.exit(1)
    
    if run_command(
        f"{sys.executable} -m pip install -r requirements_hybrid.txt",
        "Dependency installation"
    ):
        print("\n✓ All dependencies installed successfully!")
    else:
        print("\n✗ Installation failed!")
        print("  Troubleshooting:")
        print("  1. Check your internet connection")
        print("  2. Try running as Administrator")
        print("  3. Check if Python is properly installed")
        sys.exit(1)
    
    # Verify installation
    print("\n[4/4] Verifying installation...")
    verify_packages = [
        ("tensorflow", "TensorFlow"),
        ("sklearn", "scikit-learn"),
        ("easyocr", "EasyOCR"),
        ("flask", "Flask"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
    ]
    
    all_ok = True
    for module, name in verify_packages:
        try:
            __import__(module)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} (not found)")
            all_ok = False
    
    # Final status
    print("\n" + "="*80)
    if all_ok:
        print("\n✅ INSTALLATION COMPLETE!\n".center(80))
        print("""
Next steps:
  1. Train the model:
     python train_hybrid_model.py
  
  2. Test with demo:
     python use_hybrid_model.py demo
  
  3. Or start web interface:
     python app_hybrid.py

For more information, see: START_HERE.md
        """)
    else:
        print("\n⚠️  INSTALLATION COMPLETED WITH WARNINGS\n".center(80))
        print("""
Some packages may not be installed correctly.
Try running the installation again, or see SETUP_GUIDE.md for help.
        """)
    
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
