"""
Audio Processing Module
Handles audio ↔ spectrogram conversions using librosa
"""

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import soundfile as sf
from io import BytesIO
import tempfile
import os


# Constants for spectrogram generation
SAMPLE_RATE = 22050
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
FIXED_LENGTH = 128  # Fixed width for spectrograms (for CNN input)


def load_audio(audio_path, sr=SAMPLE_RATE):
    """
    Load audio file and resample to target sample rate.
    
    Args:
        audio_path: Path to audio file
        sr: Target sample rate
        
    Returns:
        y: Audio time series
        sr: Sample rate
    """
    y, sr = librosa.load(audio_path, sr=sr)
    return y, sr


def audio_to_mel_spectrogram(y, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH):
    """
    Convert audio waveform to mel spectrogram.
    
    Args:
        y: Audio time series
        sr: Sample rate
        n_mels: Number of mel bands
        n_fft: FFT window size
        hop_length: Hop length for STFT
        
    Returns:
        mel_spec_db: Mel spectrogram in dB scale
    """
    # Compute mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y, 
        sr=sr, 
        n_mels=n_mels, 
        n_fft=n_fft, 
        hop_length=hop_length
    )
    
    # Convert to dB scale
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    return mel_spec_db


def process_audio_file(audio_path, target_length=FIXED_LENGTH):
    """
    Load audio and convert to fixed-size mel spectrogram for CNN input.
    
    Args:
        audio_path: Path to audio file
        target_length: Target width of spectrogram
        
    Returns:
        mel_spec_db: Normalized mel spectrogram of fixed size
    """
    # Load audio
    y, sr = load_audio(audio_path)
    
    # Get mel spectrogram
    mel_spec_db = audio_to_mel_spectrogram(y, sr)
    
    # Pad or truncate to fixed length
    if mel_spec_db.shape[1] < target_length:
        # Pad with minimum value (silence)
        pad_width = target_length - mel_spec_db.shape[1]
        mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode='constant', constant_values=mel_spec_db.min())
    else:
        # Truncate
        mel_spec_db = mel_spec_db[:, :target_length]
    
    # Normalize to [0, 1]
    mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
    
    return mel_spec_db


def spectrogram_to_audio(mel_spec_db, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS):
    """
    Reconstruct audio from mel spectrogram using Griffin-Lim algorithm.
    
    Args:
        mel_spec_db: Mel spectrogram in dB scale
        sr: Sample rate
        n_fft: FFT window size
        hop_length: Hop length
        n_mels: Number of mel bands
        
    Returns:
        y_reconstructed: Reconstructed audio waveform
    """
    # Convert from dB back to power
    mel_spec_power = librosa.db_to_power(mel_spec_db)
    
    # Use librosa's mel_to_audio which handles the inversion properly
    # This uses the inverse mel filterbank and Griffin-Lim
    y_reconstructed = librosa.feature.inverse.mel_to_audio(
        mel_spec_power,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_iter=64
    )
    
    # Normalize audio to prevent clipping
    if np.max(np.abs(y_reconstructed)) > 0:
        y_reconstructed = y_reconstructed / np.max(np.abs(y_reconstructed)) * 0.9
    
    return y_reconstructed


def spectrogram_to_audio_from_stft(audio_path, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH):
    """
    Alternative reconstruction: Use STFT magnitude and Griffin-Lim directly.
    This typically produces better quality audio.
    
    Args:
        audio_path: Original audio file path
        sr: Sample rate
        n_fft: FFT window size
        hop_length: Hop length
        
    Returns:
        y_reconstructed: Reconstructed audio waveform
    """
    # Load original audio
    y, sr = load_audio(audio_path, sr=sr)
    
    # Compute STFT
    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(stft)
    
    # Reconstruct using Griffin-Lim
    y_reconstructed = librosa.griffinlim(
        magnitude,
        n_iter=64,
        hop_length=hop_length,
        n_fft=n_fft
    )
    
    return y_reconstructed


def create_spectrogram_image(mel_spec_db, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, save_path=None):
    """
    Create a visualization of the mel spectrogram.
    
    Args:
        mel_spec_db: Mel spectrogram in dB scale
        sr: Sample rate
        hop_length: Hop length
        save_path: Optional path to save the image
        
    Returns:
        fig: Matplotlib figure object
        image_path: Path to saved image (if save_path provided)
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    
    # Create spectrogram display
    img = librosa.display.specshow(
        mel_spec_db,
        x_axis='time',
        y_axis='mel',
        sr=sr,
        hop_length=hop_length,
        ax=ax,
        cmap='magma'
    )
    
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    ax.set_title('Mel Spectrogram')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        return fig, save_path
    
    # Save to temporary file
    temp_path = tempfile.mktemp(suffix='.png')
    plt.savefig(temp_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    return temp_path


def save_audio(y, sr, output_path):
    """
    Save audio waveform to file.
    
    Args:
        y: Audio waveform
        sr: Sample rate
        output_path: Output file path
    """
    sf.write(output_path, y, sr)
    return output_path


def get_audio_duration(audio_path):
    """Get duration of audio file in seconds."""
    y, sr = librosa.load(audio_path, sr=None)
    return librosa.get_duration(y=y, sr=sr)
