#!/usr/bin/env python
"""
HYBRID MODEL - Quick Menu Runner
Interactive menu for running all hybrid model operations
"""

import subprocess
import sys
import os
from pathlib import Path


def get_python_exe():
    """Get the Python executable to use"""
    # Check for virtual environment
    venv_python = Path(".venv/Scripts/python.exe")
    if venv_python.exists():
        return str(venv_python)
    
    # Fall back to system Python
    return sys.executable


def run_command(cmd, description):
    """Run a command in subprocess"""
    print(f"\n{'='*80}")
    print(f"[{description}]")
    print(f"{'='*80}\n")
    
    try:
        python_exe = get_python_exe()
        full_cmd = f"{python_exe} {cmd}"
        result = subprocess.run(full_cmd, shell=True)
        return result.returncode == 0
    except Exception as e:
        print(f"ERROR: {e}")
        return False


def display_menu():
    """Display the main menu"""
    print("\n" + "="*80)
    print("HYBRID MODEL - Quick Menu".center(80))
    print("="*80)
    print("""
1. Train the model (30-60 minutes)
   - Trains on PhDIndic_11 dataset
   - Creates hybrid_model.pkl + weights file
   
2. Run demo tests (2-5 minutes)
   - Tests multiple languages
   - Shows predictions with confidence
   
3. Start interactive mode
   - Type text to detect language
   - Get detailed analysis
   - Extract text from images
   
4. Start web interface (:5000)
   - Open browser to http://localhost:5000
   - Web UI for all features
   - REST API available
   
5. Run examples
   - 7 comprehensive examples
   - Learn different use cases
   
6. Check installation
   - Verify all dependencies
   - Diagnose any issues
   
0. Exit
   - Quit the menu
""")
    return input("Enter choice (0-6): ").strip()


def main():
    """Main menu runner"""
    print("\n" + "█"*80)
    print("█" + " "*78 + "█")
    print("█" + "HYBRID MODEL - INSTALLATION & QUICK START".center(78) + "█")
    print("█" + " "*78 + "█")
    print("█"*80)
    
    # Check if we're in the right directory
    if not Path("hybrid_model.py").exists():
        print("\n✗ ERROR: Not in Script_detection directory!")
        print("  Current: " + str(Path.cwd()))
        print("  Required: Script_detection/")
        sys.exit(1)
    
    # Check for virtual environment
    python_exe = get_python_exe()
    print(f"\n✓ Using Python: {python_exe}")
    
    if ".venv" in python_exe:
        print("✓ Virtual environment detected and active")
    else:
        print("⚠  Using system Python (consider using virtual environment)")
    
    print("\nStarting menu...\n")
    
    while True:
        choice = display_menu()
        
        if choice == "1":
            if run_command("train_hybrid_model.py", "MODEL TRAINING"):
                print("\n✓ Training completed!")
            else:
                print("\n✗ Training failed!")
            input("\nPress Enter to continue...")
        
        elif choice == "2":
            if run_command("use_hybrid_model.py demo", "RUNNING DEMOS"):
                print("\n✓ Demos completed!")
            else:
                print("\n✗ Demos failed!")
            input("\nPress Enter to continue...")
        
        elif choice == "3":
            run_command("use_hybrid_model.py interactive", "INTERACTIVE MODE")
        
        elif choice == "4":
            print("\n" + "="*80)
            print("[WEB SERVER]")
            print("="*80)
            print("\nStarting Flask server...")
            print("Visit: http://localhost:5000")
            print("Press CTRL+C to stop\n")
            run_command("app_hybrid.py", "FLASK SERVER")
        
        elif choice == "5":
            if run_command("examples_hybrid_model.py", "EXAMPLES"):
                print("\n✓ Examples completed!")
            else:
                print("\n✗ Examples failed!")
            input("\nPress Enter to continue...")
        
        elif choice == "6":
            if run_command("diagnose.py", "DIAGNOSTIC CHECK"):
                print("\n✓ Diagnostic completed!")
            else:
                print("\n✗ Diagnostic failed!")
            input("\nPress Enter to continue...")
        
        elif choice == "0":
            print("\nGoodbye! 👋\n")
            sys.exit(0)
        
        else:
            print("\n✗ Invalid choice. Please try again.")
            input("Press Enter to continue...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
