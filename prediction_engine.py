"""
Prediction Engine Module - Handles ensemble model predictions
"""

import os
from typing import Dict, Any

import numpy as np
import joblib


class PredictionEngine:
    """Handles ensemble model predictions for voice health classification"""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.ensemble = None
        self.expected_features = None
        
        self._load_model()
    
    def _load_model(self):
        """Load the trained ensemble model"""
        try:
            print(f"Loading ensemble model from: {self.model_path}")
            print(f"Model exists: {os.path.exists(self.model_path)}")
            
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model file not found: {self.model_path}")
            
            self.ensemble = joblib.load(self.model_path)
            self.expected_features = self._infer_expected_features()
            
            print(f"✅ Ensemble model loaded successfully")
            print(f"   Expected features: {self.expected_features}")
            
        except Exception as e:
            print(f"❌ Failed to load ensemble model: {e}")
            raise e
    
    def _infer_expected_features(self) -> int:
        """Infer the expected number of features from the trained model"""
        if self.ensemble is None:
            raise RuntimeError("Ensemble model not loaded")
        
        # Try to get feature count from estimators
        estimators = getattr(self.ensemble, "estimators_", None) or []
        
        for estimator in estimators:
            # Check named steps in pipeline
            named_steps = getattr(estimator, "named_steps", None)
            if named_steps:
                # Check scaler first
                scaler = named_steps.get("scaler")
                if scaler is not None and hasattr(scaler, "n_features_in_"):
                    return scaler.n_features_in_
                
                # Check classifiers
                for step_name in ["svm", "lr", "mlp"]:
                    clf = named_steps.get(step_name)
                    if clf is not None and hasattr(clf, "n_features_in_"):
                        return clf.n_features_in_
        
        # Check ensemble directly
        if hasattr(self.ensemble, "n_features_in_"):
            return self.ensemble.n_features_in_
        
        # Default fallback - assume standard VGGish embedding size
        print("⚠️ Could not infer feature size, using default: 12288 (96*128)")
        return 96 * 128
    
    def _prepare_features(self, embedding: np.ndarray) -> np.ndarray:
        """
        Prepare embedding features for prediction
        Uses the exact logic from the original working notebook
        
        Args:
            embedding: Raw embedding array
            
        Returns:
            Processed feature array ready for prediction
        """
        print(f"  Input embedding shape: {embedding.shape}")
        
        expected_rows = self.expected_features // 128
        print(f"  Expected features: {self.expected_features}")
        print(f"  Expected shape: ({expected_rows}, 128)")
        
        # Handle different input shapes
        if embedding.ndim == 1:
            embedding = embedding.reshape(-1, 128)
        elif embedding.ndim == 3:
            # Handle case where we get (1, 96, 128) - squeeze out batch dimension
            if embedding.shape[0] == 1:
                embedding = embedding.squeeze(0)  # (96, 128)
            else:
                # Multiple batch items - take the first one
                embedding = embedding[0]  # (96, 128)
        elif embedding.ndim > 3:
            # Flatten to 2D
            embedding = embedding.reshape(-1, 128)
        
        current_rows = embedding.shape[0]
        
        if current_rows == expected_rows:
            print(f"  Embedding shape matches: ({current_rows}, 128)")
            embedding_flat = embedding.flatten()
            final_features = embedding_flat.reshape(1, -1)
        
        elif current_rows < expected_rows:
            pad_size = expected_rows - current_rows
            print(f"  Padding: adding {pad_size} zero rows")
            embedding_padded = np.vstack([embedding, np.zeros((pad_size, 128), dtype=embedding.dtype)])
            embedding_flat = embedding_padded.flatten()
            final_features = embedding_flat.reshape(1, -1)
        
        else:
            print(f"  Truncating: keeping first {expected_rows} rows")
            embedding_truncated = embedding[:expected_rows, :]
            embedding_flat = embedding_truncated.flatten()
            final_features = embedding_flat.reshape(1, -1)
            
        print(f"  Final features shape: {final_features.shape}")
        return final_features
    
    def predict(self, embedding_path: str) -> Dict[str, Any]:
        """
        Make prediction from embedding file
        
        Args:
            embedding_path: Path to embedding .npy file
            
        Returns:
            Dict with prediction results
        """
        if self.ensemble is None:
            raise RuntimeError("Ensemble model not loaded")
        
        print(f"  Loading embeddings from: {embedding_path}")
        
        # Load embeddings
        embedding = np.load(embedding_path)
        print(f"  Loaded embedding shape: {embedding.shape}")
        
        # Prepare features
        features = self._prepare_features(embedding)
        
        # Make prediction
        print(f"  Making prediction with ensemble...")
        
        try:
            # Get prediction
            prediction = self.ensemble.predict(features)[0]
            label = 'Unhealthy' if prediction == 1 else 'Healthy'
            
            result = {
                "prediction": int(prediction),
                "label": label
            }
            
            # Get probabilities if available
            if hasattr(self.ensemble, "predict_proba"):
                probabilities = self.ensemble.predict_proba(features)[0]
                confidence = float(probabilities[prediction])
                
                result.update({
                    "confidence": confidence,
                    "probabilities": {
                        "Healthy": float(probabilities[0]),
                        "Unhealthy": float(probabilities[1])
                    }
                })
                
                print(f"  Prediction: {label}")
                print(f"  Confidence: {confidence:.2%}")
                print(f"  Probabilities: Healthy={probabilities[0]:.2%}, Unhealthy={probabilities[1]:.2%}")
            else:
                result.update({
                    "confidence": 1.0,  # No probability info available
                    "probabilities": {
                        "Healthy": 1.0 if prediction == 0 else 0.0,
                        "Unhealthy": 1.0 if prediction == 1 else 0.0
                    }
                })
                print(f"  Prediction: {label} (no confidence scores available)")
            
            return result
            
        except Exception as e:
            print(f"❌ Prediction failed: {e}")
            raise e
    
    def predict_from_array(self, embedding: np.ndarray) -> Dict[str, Any]:
        """
        Make prediction directly from embedding array
        
        Args:
            embedding: Embedding array
            
        Returns:
            Dict with prediction results
        """
        if self.ensemble is None:
            raise RuntimeError("Ensemble model not loaded")
        
        # Prepare features
        features = self._prepare_features(embedding)
        
        # Make prediction
        prediction = self.ensemble.predict(features)[0]
        label = 'Unhealthy' if prediction == 1 else 'Healthy'
        
        result = {
            "prediction": int(prediction),
            "label": label
        }
        
        # Get probabilities if available
        if hasattr(self.ensemble, "predict_proba"):
            probabilities = self.ensemble.predict_proba(features)[0]
            confidence = float(probabilities[prediction])
            
            result.update({
                "confidence": confidence,
                "probabilities": {
                    "Healthy": float(probabilities[0]),
                    "Unhealthy": float(probabilities[1])
                }
            })
        else:
            result.update({
                "confidence": 1.0,
                "probabilities": {
                    "Healthy": 1.0 if prediction == 0 else 0.0,
                    "Unhealthy": 1.0 if prediction == 1 else 0.0
                }
            })
        
        return result
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        if self.ensemble is None:
            return {"loaded": False}
        
        info = {
            "loaded": True,
            "expected_features": self.expected_features,
            "model_type": type(self.ensemble).__name__
        }
        
        # Get estimator info
        if hasattr(self.ensemble, "estimators_"):
            estimators = []
            for name, estimator in self.ensemble.estimators_:
                estimators.append({
                    "name": name,
                    "type": type(estimator).__name__
                })
            info["estimators"] = estimators
        
        return info