"""
Dataset Module
Handles TESS dataset loading and preprocessing for training
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from .audio_processing import process_audio_file, N_MELS, FIXED_LENGTH


# Emotion label mapping (handles various naming conventions)
EMOTION_LABELS = {
    'angry': 0,
    'disgust': 1,
    'fear': 2,
    'happy': 3,
    'ps': 4,                    # Pleasant Surprise (short)
    'pleasant_surprise': 4,     # Pleasant Surprise (full)
    'pleasant_surprised': 4,    # Pleasant Surprise (alternate)
    'surprise': 4,              # Surprise variation
    'sad': 5,
    'neutral': 6
}

# Reverse mapping for display
EMOTION_NAMES = {
    0: 'Angry',
    1: 'Disgust', 
    2: 'Fear',
    3: 'Happy',
    4: 'Pleasant Surprise',
    5: 'Sad',
    6: 'Neutral'
}


class TESSDataset(Dataset):
    """
    PyTorch Dataset for TESS (Toronto Emotional Speech Set) dataset.
    """
    
    def __init__(self, file_paths, labels, transform=None):
        """
        Args:
            file_paths: List of paths to audio files
            labels: List of emotion labels (integers)
            transform: Optional transform to apply to spectrograms
        """
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        audio_path = self.file_paths[idx]
        label = self.labels[idx]
        
        # Convert audio to mel spectrogram
        mel_spec = process_audio_file(audio_path)
        
        # Convert to tensor and add channel dimension
        mel_spec = torch.FloatTensor(mel_spec).unsqueeze(0)  # Shape: (1, n_mels, time)
        
        if self.transform:
            mel_spec = self.transform(mel_spec)
        
        return mel_spec, label


def parse_tess_filename(filename):
    """
    Parse emotion label from TESS filename.
    
    TESS filename format: [speaker]_[word]_[emotion].wav
    e.g., "OAF_bite_angry.wav" or "YAF_back_happy.wav"
    
    Args:
        filename: Name of the audio file
        
    Returns:
        emotion: Emotion string (lowercase)
    """
    # Remove extension and split
    name = Path(filename).stem.lower()
    parts = name.split('_')
    
    if len(parts) >= 3:
        emotion = parts[-1]  # Last part is emotion
        return emotion
    
    return None


def load_tess_dataset(data_dir):
    """
    Load TESS dataset from directory.
    
    Expected directory structure:
    data_dir/
    ├── OAF_angry/
    │   ├── OAF_back_angry.wav
    │   └── ...
    ├── OAF_disgust/
    │   └── ...
    └── ...
    
    OR flat structure:
    data_dir/
    ├── OAF_back_angry.wav
    ├── OAF_back_happy.wav
    └── ...
    
    Args:
        data_dir: Path to TESS dataset directory
        
    Returns:
        file_paths: List of audio file paths
        labels: List of corresponding emotion labels
    """
    file_paths = []
    labels = []
    
    data_path = Path(data_dir)
    
    # Check for folder structure (downloaded from Kaggle typically)
    subdirs = [d for d in data_path.iterdir() if d.is_dir()]
    
    if subdirs:
        # Dataset is organized in folders by speaker_emotion
        for subdir in subdirs:
            # Parse emotion from folder name (e.g., "OAF_angry", "YAF_happy")
            folder_name = subdir.name.lower()
            
            # Extract emotion from folder name
            emotion = None
            for emo in EMOTION_LABELS.keys():
                if emo in folder_name:
                    emotion = emo
                    break
            
            if emotion is None:
                continue
                
            label = EMOTION_LABELS[emotion]
            
            # Get all wav files in this folder
            for audio_file in subdir.glob('*.wav'):
                file_paths.append(str(audio_file))
                labels.append(label)
    else:
        # Flat structure - parse emotion from filename
        for audio_file in data_path.glob('*.wav'):
            emotion = parse_tess_filename(audio_file.name)
            
            if emotion and emotion in EMOTION_LABELS:
                file_paths.append(str(audio_file))
                labels.append(EMOTION_LABELS[emotion])
    
    print(f"Loaded {len(file_paths)} audio files from TESS dataset")
    
    # Print class distribution
    unique, counts = np.unique(labels, return_counts=True)
    print("\nClass distribution:")
    for label_id, count in zip(unique, counts):
        print(f"  {EMOTION_NAMES[label_id]}: {count}")
    
    return file_paths, labels


def create_data_loaders(data_dir, batch_size=32, test_size=0.2, random_state=42):
    """
    Create train and test data loaders.
    
    Args:
        data_dir: Path to TESS dataset
        batch_size: Batch size for training
        test_size: Fraction of data to use for testing
        random_state: Random seed for reproducibility
        
    Returns:
        train_loader: DataLoader for training
        test_loader: DataLoader for testing
    """
    # Load dataset
    file_paths, labels = load_tess_dataset(data_dir)
    
    # Split into train and test
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        file_paths, labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels
    )
    
    print(f"\nTraining samples: {len(train_paths)}")
    print(f"Testing samples: {len(test_paths)}")
    
    # Create datasets
    train_dataset = TESSDataset(train_paths, train_labels)
    test_dataset = TESSDataset(test_paths, test_labels)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return train_loader, test_loader


def preprocess_and_cache_dataset(data_dir, cache_dir='./cache'):
    """
    Preprocess all audio files and cache spectrograms for faster training.
    
    Args:
        data_dir: Path to TESS dataset
        cache_dir: Directory to save cached spectrograms
        
    Returns:
        cache_path: Path to the cached .npz file
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(exist_ok=True)
    
    cache_file = cache_path / 'tess_spectrograms.npz'
    
    if cache_file.exists():
        print(f"Loading cached spectrograms from {cache_file}")
        data = np.load(cache_file)
        return data['spectrograms'], data['labels']
    
    print("Preprocessing audio files (this may take a few minutes)...")
    
    file_paths, labels = load_tess_dataset(data_dir)
    
    spectrograms = []
    valid_labels = []
    
    for path, label in tqdm(zip(file_paths, labels), total=len(file_paths)):
        try:
            mel_spec = process_audio_file(path)
            spectrograms.append(mel_spec)
            valid_labels.append(label)
        except Exception as e:
            print(f"Error processing {path}: {e}")
            continue
    
    spectrograms = np.array(spectrograms)
    valid_labels = np.array(valid_labels)
    
    # Save cache
    np.savez(cache_file, spectrograms=spectrograms, labels=valid_labels)
    print(f"Cached spectrograms saved to {cache_file}")
    
    return spectrograms, valid_labels


class CachedTESSDataset(Dataset):
    """Dataset using pre-cached spectrograms for faster training."""
    
    def __init__(self, spectrograms, labels):
        self.spectrograms = spectrograms
        self.labels = labels
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        mel_spec = torch.FloatTensor(self.spectrograms[idx]).unsqueeze(0)
        label = self.labels[idx]
        return mel_spec, label
