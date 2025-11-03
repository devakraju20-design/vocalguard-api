#!/usr/bin/env python3
"""
VocalGuard FastAPI - AI Powered Voice Health Analyzer
"""

import os
import tempfile
import time
import uuid
from pathlib import Path
import sys
import traceback

import numpy as np
import librosa
import soundfile as sf
from scipy import signal
import torch
import joblib
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
import struct
from nspfile import read as read_nsp

# Add standalone packages to path (exactly like notebook)
sys.path.append('./standalone_packages')

from torchvggish.torchvggish.vggish import VGGish
from torchvggish.torchvggish.vggish_postprocess import Postprocessor

# Constants from notebook (need to determine these values)
TARGET_SR = 16000
CLIP_SECONDS = 1  # Assume 1 second clips for 96 frames at 100fps
MEL_BINS = 64

# Global variables
model = None
pproc = None
ensemble = None
device = None

app = FastAPI(
    title="VocalGuard Voice Analysis API",
    description="EXACT NOTEBOOK FUNCTIONS",
    version="5.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def wav_to_nsp_compatible(audio_file, nsp_file, target_sample_rate=50000):
    """Exact copy from notebook"""
    print(f"Converting: {audio_file} -> {nsp_file}")
    
    print("  Loading audio with librosa...")
    audio_array, original_sr = librosa.load(audio_file, sr=None, mono=True)
    
    audio_array = (audio_array * 32767).astype(np.int16)
    
    print(f"  Original: {len(audio_array)} samples at {original_sr} Hz")
    
    if original_sr != target_sample_rate:
        print(f"  Resampling from {original_sr} Hz to {target_sample_rate} Hz...")
        num_samples = int(len(audio_array) * target_sample_rate / original_sr)
        audio_array = signal.resample(audio_array, num_samples).astype(np.int16)
    
    print(f"  Final: {len(audio_array)} samples at {target_sample_rate} Hz")
    
    n_samples = len(audio_array)
    data_length_bytes = n_samples * 2
    max_val_a = int(np.max(np.abs(audio_array)))
    date_str = datetime.now().strftime("%b %d %H:%M:%S %Y").ljust(20)[:20]
    
    with open(nsp_file, 'wb') as f:
        hedr_chunk_size = 32
        audio_chunk_data_size = data_length_bytes
        audio_chunk_total_size = 8 + audio_chunk_data_size
        total_size = hedr_chunk_size + audio_chunk_total_size
        
        f.write(b'FORM')
        f.write(b'DS16')
        f.write(struct.pack('<I', total_size))
        
        f.write(b'HEDR')
        f.write(struct.pack('<I', 32))
        f.write(date_str.encode('ascii'))
        f.write(struct.pack('<I', target_sample_rate))
        f.write(struct.pack('<I', n_samples))
        f.write(struct.pack('<H', max_val_a))
        f.write(struct.pack('<H', 0xFFFF))
        
        f.write(b'SDA_')
        f.write(struct.pack('<I', audio_chunk_data_size))
        
        audio_array.astype('<i2').tofile(f)

def convert_nsp_to_wav(nsp_file, wav_file):
    """Exact copy from notebook (renamed from nsp_to_wav)"""
    print(f"Converting NSP to WAV: {nsp_file} -> {wav_file}")
    sample_rate, audio_data = read_nsp(nsp_file)
    
    if audio_data.ndim > 1:
        audio_data = audio_data.squeeze()
    
    sf.write(wav_file, audio_data.astype(np.int16), sample_rate)
    print(f"✓ Converted to WAV: {wav_file}")

def preprocess_audio(wav_path):
    """EXACT function from notebook"""
    x, sr = librosa.load(wav_path, sr=None)
    if sr != TARGET_SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=TARGET_SR)
    n_samples = int(CLIP_SECONDS * TARGET_SR)
    if len(x) < n_samples:
        x = np.pad(x, (0, n_samples - len(x)))
    elif len(x) > n_samples:
        x = x[:n_samples]
    print(f"✓ Preprocessed audio: {len(x)} samples at {TARGET_SR} Hz")
    return x

def get_logmel(x):
    """EXACT function from notebook"""
    mel = librosa.feature.melspectrogram(
        y=x, sr=TARGET_SR, n_fft=400, hop_length=160,
        n_mels=MEL_BINS, win_length=400, window="hann", power=2.0
    )
    logmel = librosa.power_to_db(mel)
    if logmel.shape[1] != 96:
        logmel = librosa.util.fix_length(logmel, size=96, axis=1)
    print(f"✓ Log-mel spectrogram: {logmel.T.shape}")
    return logmel.T

def extract_vggish_embedding(logmel_path, model, pproc, device):
    """EXACT function from notebook"""
    logmel = np.load(logmel_path)

    if logmel.shape != (96, 64):
        raise ValueError(f"Invalid logmel shape: {logmel.shape}")

    logmel_tensor = torch.from_numpy(logmel).float().unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model.features(logmel_tensor)

    embedding_np = embedding.cpu().numpy()
    if embedding_np.ndim > 2:
        embedding_np = embedding_np.reshape(-1, 128)

    embedding_pp = pproc.postprocess(embedding_np)
    print(f"✓ VGGish embedding: {embedding_pp.shape}")
    return embedding_pp

def verify_nsp_readable(nsp_path):
    """Basic NSP verification"""
    try:
        sample_rate, audio_data = read_nsp(nsp_path)
        print(f"\nVerifying NSP file with nspfile library: {nsp_path}")
        print(f"✓ Successfully read NSP file")
        print(f"  Sample rate: {sample_rate} Hz")
        print(f"  Audio shape: {audio_data.shape}")
        print(f"  Audio dtype: {audio_data.dtype}")
        print(f"  Audio range: [{audio_data.min()}, {audio_data.max()}]")
        print(f"  Duration: {len(audio_data) / sample_rate:.2f} seconds")
        return True
    except Exception as e:
        print(f"❌ NSP verification failed: {e}")
        return False

def infer_expected_features(ensemble):
    """Exact copy from notebook"""
    estimators = getattr(ensemble, "estimators_", None) or []
    for est in estimators:
        named_steps = getattr(est, "named_steps", None)
        if named_steps:
            scaler = named_steps.get("scaler")
            if scaler is not None and hasattr(scaler, "n_features_in_"):
                return scaler.n_features_in_
            
            for step_name in ["svm", "lr", "mlp"]:
                clf = named_steps.get(step_name)
                if clf is not None and hasattr(clf, "n_features_in_"):
                    return clf.n_features_in_

    if hasattr(ensemble, "n_features_in_"):
        return ensemble.n_features_in_

    raise ValueError(
        "Could not infer expected feature size from the ensemble. "
        "Make sure the loaded ensemble is fitted."
    )

def prepare_for_prediction(embedding, expected_features):
    """Exact copy from notebook"""
    print(f"Input embedding shape: {embedding.shape}")

    expected_rows = expected_features // 128
    print(f"Expected features: {expected_features}")
    print(f"Expected shape: ({expected_rows}, 128)")

    if embedding.ndim == 1:
        embedding = embedding.reshape(-1, 128)

    current_rows = embedding.shape[0]

    if current_rows == expected_rows:
        print(f"Embedding shape matches: ({current_rows}, 128)")
        embedding_flat = embedding.flatten()
        return embedding_flat.reshape(1, -1)

    elif current_rows < expected_rows:
        pad_size = expected_rows - current_rows
        print(f"Padding: adding {pad_size} zero rows")
        embedding_padded = np.vstack([embedding, np.zeros((pad_size, 128), dtype=embedding.dtype)])
        embedding_flat = embedding_padded.flatten()
        return embedding_flat.reshape(1, -1)

    else:
        print(f"Truncating: keeping first {expected_rows} rows")
        embedding_truncated = embedding[:expected_rows, :]
        embedding_flat = embedding_truncated.flatten()
        return embedding_flat.reshape(1, -1)

def predict_with_ensemble(embedding, ensemble):
    """Exact copy from notebook logic with JSON-safe outputs"""
    print(f"Loaded embedding: {embedding.shape}")

    expected_features = infer_expected_features(ensemble)
    X_new = prepare_for_prediction(embedding, expected_features)

    print(f"Prepared features shape: {X_new.shape}")

    pred = ensemble.predict(X_new)[0]
    label = 'Unhealthy' if pred == 1 else 'Healthy'

    # Convert numpy types to Python native types for JSON serialization
    result = {
        "prediction": int(pred),
        "label": label
    }

    if hasattr(ensemble, "predict_proba"):
        proba = ensemble.predict_proba(X_new)[0]
        result.update({
            "confidence": float(proba[pred]),
            "probabilities": {
                "Healthy": float(proba[0]),
                "Unhealthy": float(proba[1])
            }
        })
        print(f"Prediction: {label}")
        print(f"Confidence: {proba[pred]:.2%}")
        print(f"Probabilities: Healthy={proba[0]:.2%}, Unhealthy={proba[1]:.2%}")
    else:
        result.update({
            "confidence": 1.0,
            "probabilities": {
                "Healthy": 1.0 if pred == 0 else 0.0,
                "Unhealthy": 1.0 if pred == 1 else 0.0
            }
        })
        print(f"Prediction: {label}")

    return result

@app.on_event("startup")
async def startup_event():
    """Initialize models exactly like notebook"""
    global model, pproc, ensemble, device
    
    print("🚀 Initializing models exactly like notebook...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load VGGish exactly like notebook
    try:
        model = VGGish(pretrained=False, postprocess=False, urls={})
        model.load_state_dict(torch.load("./models/vggish-10086976.pth"))
        model = model.to(device).eval()
        pproc = Postprocessor("./models/vggish_pca_params.npz")
        print("✓ VGGish model loaded")
    except Exception as e:
        print(f"❌ VGGish failed: {e}")
        traceback.print_exc()
        raise e
    
    # Load ensemble exactly like notebook
    try:
        ensemble = joblib.load("./models/ensemble_model.pkl")
        print("✓ Ensemble model loaded")
    except Exception as e:
        print(f"❌ Ensemble failed: {e}")
        traceback.print_exc()
        raise e

@app.get("/")
async def root():
    return {"message": "VocalGuard - EXACT NOTEBOOK FUNCTIONS!", "status": "ready"}

@app.post("/predict-voice")
async def predict_voice(file: UploadFile = File(...)):
    """Process audio using EXACT notebook pipeline functions"""
    
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()
    
    print(f"🎵 Processing request {request_id}: {file.filename}")
    
    try:
        # Save uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as temp_audio:
            content = await file.read()
            temp_audio.write(content)
            temp_audio.flush()
            
            print(f"📁 Saved: {temp_audio.name} ({len(content)} bytes)")
        
        # EXACT NOTEBOOK PIPELINE using process_audio_file_complete logic
        print("\n[1/5] Converting audio to NSP format...")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".nsp") as temp_nsp:
            wav_to_nsp_compatible(temp_audio.name, temp_nsp.name)
        
        print("\n[2/5] Verifying NSP file...")
        if not verify_nsp_readable(temp_nsp.name):
            raise RuntimeError("NSP file is not readable!")
        
        print("\n[3/5] Converting NSP to WAV...")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_wav:
            convert_nsp_to_wav(temp_nsp.name, temp_wav.name)
        
        print("\n[4/5] Extracting log-mel spectrogram...")
        x = preprocess_audio(temp_wav.name)
        logmel = get_logmel(x)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".npy") as temp_logmel:
            np.save(temp_logmel.name, logmel)
            print(f"✓ Saved log-mel to: {temp_logmel.name}")
        
        print("\n[5/5] Extracting VGGish embedding...")
        embedding = extract_vggish_embedding(temp_logmel.name, model, pproc, device)
        print(f"✓ Final embedding shape: {embedding.shape}")
        print(f"✓ Final embedding dtype: {embedding.dtype}")
        print(f"✓ Final embedding range: [{embedding.min():.4f}, {embedding.max():.4f}]")
        print(f"✓ First few values: {embedding[0, :5]}")
        
        print("\n[6/6] Ensemble prediction...")
        result = predict_with_ensemble(embedding, ensemble)
        
        # Add metadata
        result.update({
            "processing_time": float(time.time() - start_time),
            "request_id": request_id
        })
        
        print(f"✅ Request {request_id} completed: {result['label']} ({result['confidence']:.2%})")
        
        return result
        
    except Exception as e:
        error_msg = f"Processing failed: {str(e)}"
        print(f"❌ Request {request_id} failed: {error_msg}")
        print(f"❌ Full traceback:")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=error_msg)
        
    finally:
        # Cleanup temp files
        temp_files = []
        if 'temp_audio' in locals():
            temp_files.append(temp_audio.name)
        if 'temp_nsp' in locals():
            temp_files.append(temp_nsp.name)
        if 'temp_wav' in locals():
            temp_files.append(temp_wav.name)
        if 'temp_logmel' in locals():
            temp_files.append(temp_logmel.name)
            
        for temp_path in temp_files:
            try:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
            except:
                pass

if __name__ == "__main__":
    print("🚀 Starting VocalGuard API - EXACT NOTEBOOK FUNCTIONS!")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)