#!/usr/bin/env python3
"""
Installation script for voice functionality dependencies
"""
import subprocess
import sys
import os

def install_package(package):
    """Install a package using pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ Successfully installed {package}")
        return True
    except subprocess.CalledProcessError:
        print(f"❌ Failed to install {package}")
        return False

def main():
    print("🚀 Installing voice functionality dependencies...")
    print("=" * 50)
    
    packages = [
        "openai-whisper",
        "gtts",
        "pydub",
        "SpeechRecognition"
    ]
    
    success_count = 0
    for package in packages:
        print(f"\n📦 Installing {package}...")
        if install_package(package):
            success_count += 1
    
    print("\n" + "=" * 50)
    print(f"✅ Installation complete! {success_count}/{len(packages)} packages installed successfully.")
    
    if success_count == len(packages):
        print("\n🎉 All dependencies installed! You can now use voice functionality.")
        print("\n📝 Next steps:")
        print("1. Run: python manage.py runserver")
        print("2. Open http://127.0.0.1:8000/")
        print("3. Click 'Start Recording' and speak your 5 values")
        print("4. The system will convert speech to text, make prediction, and speak the result!")
    else:
        print(f"\n⚠️  Some packages failed to install. Please install them manually:")
        print("pip install openai-whisper gtts pydub SpeechRecognition")

if __name__ == "__main__":
    main()