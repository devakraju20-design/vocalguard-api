"""
Configuration module for VocalGuard FastAPI
"""

import os
from pathlib import Path

class Config:
    """Configuration settings for VocalGuard API"""
    
    # Model paths
    BASE_DIR = Path(__file__).parent
    MODELS_DIR = BASE_DIR / "models"
    
    # Model files
    ENSEMBLE_MODEL_PATH = MODELS_DIR / "ensemble_model.pkl"
    VGGISH_WEIGHTS_PATH = MODELS_DIR / "vggish-10086976.pth"
    VGGISH_PCA_PATH = MODELS_DIR / "vggish_pca_params.npz"
    
    # Standalone packages directory
    STANDALONE_DIR = BASE_DIR / "standalone_packages"
    
    # API settings
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
    ALLOWED_EXTENSIONS = {'.mp3', '.wav', '.m4a', '.flac', '.ogg'}
    
    # Processing settings
    TARGET_SAMPLE_RATE = 16000  # VGGish requires 16kHz
    
    @classmethod
    def validate_setup(cls) -> dict:
        """Validate that all required files exist"""
        issues = []
        
        # Check model files
        if not cls.ENSEMBLE_MODEL_PATH.exists():
            issues.append(f"Ensemble model not found: {cls.ENSEMBLE_MODEL_PATH}")
        
        if not cls.VGGISH_WEIGHTS_PATH.exists():
            issues.append(f"VGGish weights not found: {cls.VGGISH_WEIGHTS_PATH}")
        
        if not cls.VGGISH_PCA_PATH.exists():
            issues.append(f"VGGish PCA params not found: {cls.VGGISH_PCA_PATH}")
        
        # Check standalone packages
        if not cls.STANDALONE_DIR.exists():
            issues.append(f"Standalone packages directory not found: {cls.STANDALONE_DIR}")
        
        torchvggish_dir = cls.STANDALONE_DIR / "torchvggish"
        if not torchvggish_dir.exists():
            issues.append(f"TorchVGGish package not found: {torchvggish_dir}")
        
        return {
            "valid": len(issues) == 0,
            "issues": issues
        }
    
    @classmethod
    def get_paths(cls) -> dict:
        """Get all important paths for debugging"""
        return {
            "base_dir": str(cls.BASE_DIR),
            "models_dir": str(cls.MODELS_DIR),
            "ensemble_model": str(cls.ENSEMBLE_MODEL_PATH),
            "vggish_weights": str(cls.VGGISH_WEIGHTS_PATH),
            "vggish_pca": str(cls.VGGISH_PCA_PATH),
            "standalone_dir": str(cls.STANDALONE_DIR)
        }