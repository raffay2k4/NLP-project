# Audio Emotion Classifier

A complete NLP course project that classifies emotions from speech audio using the TESS (Toronto Emotional Speech Set) dataset.

## Features

- 🎵 **Audio to Spectrogram**: Convert audio files to mel spectrograms
- 🧠 **Emotion Classification**: CNN classifier for 7 emotions
- 📝 **Speech Transcription**: OpenAI Whisper integration
- 🔊 **Audio Reconstruction**: Griffin-Lim spectrogram inversion
- 🎨 **Interactive UI**: Modern Gradio web interface

## Emotions Detected

| Emotion | Emoji |
|---------|-------|
| Angry | 😠 |
| Disgust | 🤢 |
| Fear | 😨 |
| Happy | 😊 |
| Pleasant Surprise | 😲 |
| Sad | 😢 |
| Neutral | 😐 |

## Installation

1. **Clone/Download the project**

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   # source venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Install FFmpeg** (required for Whisper):
   - Windows: `choco install ffmpeg` or download from https://ffmpeg.org/
   - Linux: `sudo apt install ffmpeg`
   - Mac: `brew install ffmpeg`

## Dataset Setup

1. **Download TESS dataset** from Kaggle:
   - Visit: https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess
   - Download and extract to `data/TESS/`

2. **Expected folder structure**:
   ```
   data/
   └── TESS/
       ├── OAF_angry/
       ├── OAF_disgust/
       ├── OAF_fear/
       ├── OAF_happy/
       ├── OAF_neutral/
       ├── OAF_ps/
       ├── OAF_sad/
       ├── YAF_angry/
       └── ...
   ```

## Training the Model

```bash
python src/train.py --data_dir ./data/TESS --epochs 50
```

### Training Options:
- `--data_dir`: Path to TESS dataset (default: `./data/TESS`)
- `--model_path`: Where to save trained model (default: `./models/emotion_classifier.pth`)
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size (default: 32)
- `--lr`: Learning rate (default: 0.001)

## Running the Application

```bash
python app.py
```

This will start the Gradio interface at `http://127.0.0.1:7860`

## Project Structure

```
Nlp Project/
├── app.py                    # Gradio web interface
├── requirements.txt          # Dependencies
├── README.md                 # This file
├── data/
│   └── TESS/                 # Dataset (download separately)
├── models/
│   └── emotion_classifier.pth # Trained model
└── src/
    ├── __init__.py
    ├── audio_processing.py   # Audio ↔ Spectrogram conversion
    ├── classifier.py         # CNN model architecture
    ├── dataset.py            # Data loading utilities
    ├── train.py              # Training script
    └── transcription.py      # Whisper integration
```

## Technical Details

### Audio Processing
- Sample Rate: 22,050 Hz
- Mel Bands: 128
- FFT Window: 2048
- Hop Length: 512
- Spectrogram Size: 128 x 128 (fixed for CNN)

### CNN Architecture
- 4 Convolutional blocks with BatchNorm and MaxPool
- 3 Fully connected layers with Dropout
- Output: 7 emotion classes

### Transcription
- Model: OpenAI Whisper (base by default)
- Language: English

## Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)
- FFmpeg (for Whisper)

## License

This project is for educational purposes as part of an NLP course.

## Acknowledgments

- TESS Dataset: University of Toronto
- Whisper: OpenAI
- Mel Spectrogram & Griffin-Lim: librosa
