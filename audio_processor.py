"""
Audio Processor Module - Handles audio format conversion and preprocessing
"""

import os
import struct
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import numpy as np
import librosa
import soundfile as sf
from scipy import signal
from nspfile import read as read_nsp


class AudioProcessor:
    """Handles audio preprocessing pipeline: MP3 -> NSP -> LogMel"""
    
    def __init__(self, target_sample_rate: int = 50000, logmel_sample_rate: int = 16000):
        self.target_sample_rate = target_sample_rate
        self.logmel_sample_rate = logmel_sample_rate
        
    def convert_to_nsp(self, audio_file: str, nsp_file: str) -> Dict[str, Any]:
        """
        Convert audio file to NSP format
        
        Args:
            audio_file: Path to input audio file
            nsp_file: Path to output NSP file
            
        Returns:
            Dict with conversion metadata
        """
        print(f"  Converting: {audio_file} -> {nsp_file}")
        
        # Load audio with librosa
        print("  Loading audio with librosa...")
        audio_array, original_sr = librosa.load(audio_file, sr=None, mono=True)
        
        # Convert to int16
        audio_array = (audio_array * 32767).astype(np.int16)
        original_samples = len(audio_array)
        
        print(f"  Original: {original_samples} samples at {original_sr} Hz")
        
        # Resample if needed
        if original_sr != self.target_sample_rate:
            print(f"  Resampling from {original_sr} Hz to {self.target_sample_rate} Hz...")
            num_samples = int(len(audio_array) * self.target_sample_rate / original_sr)
            audio_array = signal.resample(audio_array, num_samples).astype(np.int16)
        
        final_samples = len(audio_array)
        print(f"  Final: {final_samples} samples at {self.target_sample_rate} Hz")
        
        # Create NSP file
        self._write_nsp_file(audio_array, nsp_file)
        
        # Verify the file
        file_size = os.path.getsize(nsp_file)
        duration = final_samples / self.target_sample_rate
        
        print(f"✓ Created: {nsp_file}")
        print(f"  Samples: {final_samples}")
        print(f"  Data bytes: {final_samples * 2}")
        print(f"  Duration: {duration:.2f} seconds")
        
        return {
            "original_samples": original_samples,
            "original_sample_rate": original_sr,
            "final_samples": final_samples,
            "final_sample_rate": self.target_sample_rate,
            "duration_seconds": duration,
            "file_size_bytes": file_size
        }
    
    def _write_nsp_file(self, audio_array: np.ndarray, nsp_file: str):
        """Write audio data to NSP format file - matches original working format"""
        n_samples = len(audio_array)
        data_length_bytes = n_samples * 2
        max_val_a = int(np.max(np.abs(audio_array)))
        date_str = datetime.now().strftime("%b %d %H:%M:%S %Y").ljust(20)[:20]
        
        with open(nsp_file, 'wb') as f:
            # Calculate chunk sizes - matches original exactly
            hedr_chunk_size = 32  # HEDR data size (original variable name)
            audio_chunk_data_size = data_length_bytes
            audio_chunk_total_size = 8 + audio_chunk_data_size  # SDA_ header + data
            
            # Total size calculation matches original logic:
            # hedr_chunk_size (32) + audio_chunk_total_size (8 + data)
            # This actually means: HEDR data size + full SDA_ chunk size
            # The FORM header (12 bytes) is not included in this calculation
            total_size = hedr_chunk_size + audio_chunk_total_size
            
            # Write FORM header
            f.write(b'FORM')
            f.write(b'DS16') 
            f.write(struct.pack('<I', total_size))
            
            # Write HEDR chunk - matches original exactly
            f.write(b'HEDR')
            f.write(struct.pack('<I', 32))  # HEDR data size
            f.write(date_str.encode('ascii'))  # 20 bytes
            f.write(struct.pack('<I', self.target_sample_rate))  # 4 bytes
            f.write(struct.pack('<I', n_samples))  # 4 bytes
            f.write(struct.pack('<H', max_val_a))  # 2 bytes  
            f.write(struct.pack('<H', 0xFFFF))     # 2 bytes
            # Total HEDR data: 32 bytes ✓
            
            # Write SDA_ chunk - matches original
            f.write(b'SDA_')
            f.write(struct.pack('<I', audio_chunk_data_size))
            
            # Write audio data using original method
            audio_array.astype('<i2').tofile(f)
    
    def extract_logmel(self, nsp_file: str, logmel_file: str) -> Dict[str, Any]:
        """
        Extract log-mel spectrogram from NSP file
        
        Args:
            nsp_file: Path to NSP file
            logmel_file: Path to save log-mel spectrogram
            
        Returns:
            Dict with extraction metadata
        """
        print(f"  Extracting log-mel from: {nsp_file}")
        
        # Read NSP file
        sample_rate, audio_data = read_nsp(nsp_file)
        print(f"  NSP sample rate: {sample_rate} Hz")
        print(f"  Audio shape: {audio_data.shape}")
        
        # Convert to mono if stereo
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)
        
        # Convert to float32 and normalize
        audio_float = audio_data.astype(np.float32)
        if audio_float.dtype == np.int16:
            audio_float = audio_float / 32768.0
        
        # Resample to 16kHz for VGGish compatibility
        if sample_rate != self.logmel_sample_rate:
            print(f"  Resampling from {sample_rate} Hz to {self.logmel_sample_rate} Hz...")
            audio_float = librosa.resample(
                audio_float, 
                orig_sr=sample_rate, 
                target_sr=self.logmel_sample_rate
            )
        
        print(f"✓ Preprocessed audio: {len(audio_float)} samples at {self.logmel_sample_rate} Hz")
        
        # Extract log-mel spectrogram (VGGish parameters)
        # VGGish uses 96 mel bins, 64 frames per second
        hop_length = self.logmel_sample_rate // 100  # 10ms hop
        n_fft = 400  # 25ms window
        
        # Compute mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio_float,
            sr=self.logmel_sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=64,
            fmin=125,
            fmax=7500
        )
        
        # Convert to log scale
        log_mel = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Transpose to match VGGish format (time, freq) -> (96, 64)
        log_mel = log_mel.T
        
        # Pad or truncate to 96 frames (approximately 1 second chunks)
        if log_mel.shape[0] < 96:
            # Pad with zeros
            pad_width = 96 - log_mel.shape[0]
            log_mel = np.pad(log_mel, ((0, pad_width), (0, 0)), mode='constant')
        else:
            # Take first 96 frames
            log_mel = log_mel[:96, :]
        
        print(f"✓ Log-mel spectrogram: {log_mel.shape}")
        
        # Save log-mel spectrogram
        np.save(logmel_file, log_mel.astype(np.float32))
        print(f"✓ Saved log-mel to: {logmel_file}")
        
        return {
            "shape": log_mel.shape,
            "dtype": str(log_mel.dtype),
            "sample_rate": self.logmel_sample_rate,
            "n_fft": n_fft,
            "hop_length": hop_length,
            "n_mels": 64,
            "min_value": float(log_mel.min()),
            "max_value": float(log_mel.max())
        }
    
    def verify_nsp_file(self, nsp_file: str) -> Dict[str, Any]:
        """Verify NSP file integrity"""
        try:
            sample_rate, audio_data = read_nsp(nsp_file)
            duration = len(audio_data) / sample_rate
            
            return {
                "valid": True,
                "sample_rate": sample_rate,
                "shape": audio_data.shape,
                "dtype": str(audio_data.dtype),
                "duration": duration,
                "min_value": int(audio_data.min()),
                "max_value": int(audio_data.max())
            }
        except Exception as e:
            return {
                "valid": False,
                "error": str(e)
            }