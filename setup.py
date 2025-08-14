#!/usr/bin/env python3
"""
Setup script for the Droplet Freezing Detection System.
Helps users get started with the system.
"""

import os
import subprocess
import sys
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required!")
        print(f"   Current version: {sys.version}")
        return False
    print(f"✅ Python version: {sys.version}")
    return True

def install_dependencies():
    """Install required dependencies."""
    print("\n📦 Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully!")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies!")
        return False

def create_directories():
    """Create necessary directories."""
    print("\n📁 Creating directories...")
    directories = [
        "uploads/videos",
        "uploads/temperature_logs",
        "results/processed_data",
        "results/visualizations",
        "results/reports",
        "results/logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"   Created: {directory}")
    
    print("✅ Directories created successfully!")

def test_installation():
    """Test if the installation is working."""
    print("\n🧪 Testing installation...")
    
    try:
        # Test imports
        import cv2
        import numpy as np
        import pandas as pd
        import fastapi
        import uvicorn
        
        # Test configuration
        from src.utils.config_manager import ConfigManager
        config = ConfigManager()
        
        print("✅ All imports successful!")
        print("✅ Configuration loaded successfully!")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

def show_next_steps():
    """Show next steps to the user."""
    print("\n🚀 Setup complete! Next steps:")
    print("\n1. Start the web server:")
    print("   python run_server.py")
    print("\n2. Open your browser and go to:")
    print("   http://localhost:8000")
    print("\n3. Upload your video and temperature log files")
    print("\n4. For CLI usage:")
    print("   python main.py --video your_video.mp4 --temperature-log your_temp.csv")
    print("\n5. Sample data is available in:")
    print("   data/data_logs/sample_temperature_log.csv")
    print("\n📖 For more information, see README.md")

def main():
    """Main setup function."""
    print("🔬 Droplet Freezing Detection System Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Test installation
    if not test_installation():
        print("\n⚠️  Installation test failed, but you can still try running the system.")
    
    # Show next steps
    show_next_steps()

if __name__ == "__main__":
    main() 