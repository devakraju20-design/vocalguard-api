# VocalGuard API

> Advanced voice analysis system for detecting vocal health conditions using machine learning and deep neural networks.

## Overview

VocalGuard API is a sophisticated voice analysis system that combines advanced audio processing with machine learning to assess vocal health. The system processes audio files through a comprehensive pipeline including NSP format conversion, mel-spectrogram extraction, VGGish embeddings, and ensemble classification.

## Architecture

The API implements a multi-stage processing pipeline:

1. **Audio Preprocessing**: Converts input audio to NSP format and standardizes sampling rates
2. **Feature Extraction**: Generates log-mel spectrograms optimized for voice analysis
3. **Deep Learning Embeddings**: Utilizes VGGish neural network for rich audio feature representation
4. **Ensemble Classification**: Employs multiple ML algorithms (SVM, Logistic Regression, MLP) for robust predictions

## 🔧 Technical Stack

- **Framework**: FastAPI with async support
- **ML/DL**: PyTorch, scikit-learn, VGGish
- **Audio Processing**: librosa, soundfile, scipy
- **Deployment**: Uvicorn ASGI server

## Prerequisites

- Python 3.8+
- CUDA-compatible GPU (optional, for faster processing)
- 4GB+ RAM recommended

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd vocalguard-api
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install --index-url https://download.pytorch.org/whl/cu118 torch==2.3.1+cu118 torchvision==0.18.1+cu118 torchaudio==2.3.1+cu118
   
   pip install -r requirements.txt
   ```

4. **Download model files**:
   Ensure the following files are present:
   ```
   ./standalone_packages/torchvggish/vggish-10086976.pth
   ./standalone_packages/torchvggish/torchvggish/vggish_pca_params.npz
   ./models/ensemble_model.pkl
   ```

## Quick Start

1. **Start the API server**:
   ```bash
   python main.py
   ```

2. **Verify installation**:
   ```bash
   curl http://localhost:8000/
   ```

3. **Test voice analysis**:
   ```bash
   curl -X POST \
     http://localhost:8000/predict-voice \
     -H "Content-Type: multipart/form-data" \
     -F "file=@sample_audio.mp3"
   ```

## 📝 API Documentation

### Endpoints

#### `GET /`
Returns API status and basic information.

**Response**:
```json
{
  "message": "VocalGuard - AI Voice Analyzer!",
  "status": "ready"
}
```

#### `POST /predict-voice`
Analyzes uploaded audio file for vocal health assessment.

**Parameters**:
- `file` (form-data): Audio file (MP3, WAV)

**Response**:
```json
{
  "prediction": 1,
  "label": "Unhealthy",
  "confidence": 0.8755,
  "probabilities": {
    "Healthy": 0.1245,
    "Unhealthy": 0.8755
  },
  "processing_time": 2.34,
  "request_id": "abc12345"
}
```

**Status Codes**:
- `200`: Successful analysis
- `400`: Invalid file format or missing file
- `500`: Internal processing error

## Processing Pipeline

### Stage 1: Audio Preprocessing
- Converts audio to NSP format at 50kHz sampling rate
- Normalizes audio levels and handles various input formats

### Stage 2: Feature Extraction
- Resamples to 16kHz for optimal voice analysis
- Generates 96x64 log-mel spectrograms using librosa
- Applies power-to-dB conversion for enhanced feature representation

### Stage 3: VGGish Embeddings
- Processes spectrograms through pre-trained VGGish model
- Applies PCA postprocessing for dimensionality optimization
- Outputs quantized uint8 embeddings (96x128)

### Stage 4: Ensemble Classification
- Combines predictions from SVM, Logistic Regression, and MLP classifiers
- Uses soft voting for robust decision making
- Provides confidence scores and probability distributions

## Configuration

Key parameters can be modified in the source code:

```python
TARGET_SR = 16000      # Target sampling rate
CLIP_SECONDS = 1       # Audio clip duration
MEL_BINS = 64         # Number of mel frequency bins
```

## Error Handling

The API includes comprehensive error handling:

- **File validation**: Checks file format and size
- **Processing errors**: Graceful handling of model failures
- **Resource management**: Automatic cleanup of temporary files
- **Detailed logging**: Request tracking and debugging information

## Performance

- **Processing time**: ~2-5 seconds per audio file
- **Memory usage**: ~500MB baseline + ~200MB per concurrent request
- **Supported formats**: MP3, WAV
- **GPU acceleration**: Automatic CUDA detection and utilization

## Security Features

- CORS configuration for cross-origin requests
- File size limits and format validation
- Temporary file cleanup
- Request rate limiting (configurable)

## Monitoring

The API provides built-in monitoring:

- Request logging with unique IDs
- Processing time tracking
- Error rate monitoring
- Resource usage metrics

## Deployment

### Development
```bash
python main.py
```

### Production
```bash
# Using Gunicorn
gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

## Troubleshooting

### Common Issues

1. **CUDA out of memory**:
   - Reduce batch size or use CPU-only mode
   - Add `CUDA_VISIBLE_DEVICES=""` to force CPU usage

2. **Model files not found**:
   - Verify all model files are in correct directories
   - Check file permissions and paths

3. **Audio processing errors**:
   - Ensure input audio is valid and not corrupted
   - Check supported file formats

### Debug Mode
Enable detailed logging:
```bash
export PYTHONPATH=.
export LOG_LEVEL=DEBUG
python main.py
```

## Support

For technical support and bug reports:
- Check the logs for detailed error messages
- Verify all dependencies are correctly installed
- Ensure model files are properly downloaded

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

---

**VocalGuard API** - Advanced voice analysis for better health outcomes.