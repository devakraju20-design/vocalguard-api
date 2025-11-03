#!/usr/bin/env python3
"""
Setup Script for VocalGuard API
Prepares the environment and copies necessary files from the original project
"""

import os
import shutil
import sys
from pathlib import Path


def setup_api_environment(source_dir: str, api_dir: str):
    """
    Setup the API environment by copying necessary files from the source project
    
    Args:
        source_dir: Path to the original VocalGuard project
        api_dir: Path to the API directory
    """
    
    source_path = Path(source_dir)
    api_path = Path(api_dir)
    
    print("🚀 Setting up VocalGuard API environment...")
    print(f"   Source: {source_path}")
    print(f"   API Dir: {api_path}")
    
    # Create directories
    models_dir = api_path / "models"
    standalone_dir = api_path / "standalone_packages"
    
    models_dir.mkdir(exist_ok=True)
    standalone_dir.mkdir(exist_ok=True)
    
    # Copy model files
    print("\n📂 Copying model files...")
    model_files = [
        "models/ensemble_model.pkl"
    ]
    
    for model_file in model_files:
        src = source_path / model_file
        dst = api_path / model_file
        
        if src.exists():
            shutil.copy2(src, dst)
            print(f"   ✅ Copied: {model_file}")
        else:
            print(f"   ⚠️  Missing: {model_file}")
    
    # Copy standalone packages
    print("\n📦 Copying standalone packages...")
    if (source_path / "standalone_packages").exists():
        # Copy the entire standalone_packages directory
        src_standalone = source_path / "standalone_packages"
        dst_standalone = api_path / "standalone_packages"
        
        if dst_standalone.exists():
            shutil.rmtree(dst_standalone)
        
        shutil.copytree(src_standalone, dst_standalone)
        print(f"   ✅ Copied: standalone_packages/")
    else:
        print(f"   ⚠️  Missing: standalone_packages/")
    
    # Copy VGGish model files specifically
    print("\n🧠 Copying VGGish model files...")
    vggish_files = [
        "standalone_packages/torchvggish/vggish-10086976.pth",
        "standalone_packages/torchvggish/torchvggish/vggish_pca_params.npz"
    ]
    
    for vggish_file in vggish_files:
        src = source_path / vggish_file
        if src.exists():
            # Also copy to models directory for easier access
            dst_models = models_dir / src.name
            shutil.copy2(src, dst_models)
            print(f"   ✅ Copied to models/: {src.name}")
        else:
            print(f"   ⚠️  Missing: {vggish_file}")
    
    # Create test directory structure
    test_dir = api_path / "test_files"
    test_dir.mkdir(exist_ok=True)
    
    # Copy a test audio file if available
    if (source_path / "inputs").exists():
        test_files = list((source_path / "inputs").glob("*.mp3"))
        if test_files:
            test_audio = test_files[0]
            dst_test = test_dir / f"test_audio.mp3"
            shutil.copy2(test_audio, dst_test)
            print(f"   ✅ Copied test file: {dst_test.name}")
    
    print("\n📋 Setup Summary:")
    print(f"   Models directory: {models_dir}")
    print(f"   Standalone packages: {standalone_dir}")
    print(f"   Test files: {test_dir}")
    
    # Validate setup
    print("\n🔍 Validating setup...")
    from config import Config
    
    status = Config.validate_setup()
    
    if status["valid"]:
        print("   ✅ Setup validation passed!")
    else:
        print("   ⚠️  Setup validation issues found:")
        for issue in status["issues"]:
            print(f"      - {issue}")
    
    print("\n🎉 VocalGuard API setup complete!")
    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Start the API: python main.py")
    print("3. Test the API: curl -X POST -F 'file=@test_files/test_audio.mp3' http://localhost:8000/predict-voice")
    print("4. View documentation: http://localhost:8000/docs")


def create_docker_files(api_dir: str):
    """Create Docker configuration files"""
    api_path = Path(api_dir)
    
    # Dockerfile
    dockerfile_content = '''FROM python:3.12-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    libsndfile1 \\
    ffmpeg \\
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \\
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
'''
    
    # docker-compose.yml
    compose_content = '''version: '3.8'

services:
  vocalguard-api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - VOCALGUARD_ENV=production
    volumes:
      - ./models:/app/models:ro
      - ./standalone_packages:/app/standalone_packages:ro
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
'''
    
    # .dockerignore
    dockerignore_content = '''__pycache__
*.pyc
*.pyo
*.pyd
.Python
env
pip-log.txt
pip-delete-this-directory.txt
.tox
.coverage
.coverage.*
.cache
nosetests.xml
coverage.xml
*.cover
*.log
.git
.mypy_cache
.pytest_cache
.hypothesis

# Test files
test_files/
*.mp3
*.wav
'''
    
    # Write files
    (api_path / "Dockerfile").write_text(dockerfile_content)
    (api_path / "docker-compose.yml").write_text(compose_content)
    (api_path / ".dockerignore").write_text(dockerignore_content)
    
    print("   ✅ Created Docker configuration files")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python setup.py <source_dir> <api_dir>")
        print("Example: python setup.py /path/to/vocalguard /path/to/vocalguard-api")
        sys.exit(1)
    
    source_dir = sys.argv[1]
    api_dir = sys.argv[2]
    
    if not Path(source_dir).exists():
        print(f"❌ Source directory does not exist: {source_dir}")
        sys.exit(1)
    
    setup_api_environment(source_dir, api_dir)
    create_docker_files(api_dir)