"""
Download TESS Dataset - Alternative approach using direct download
"""

import os
import sys
import zipfile
import urllib.request
from pathlib import Path
import shutil

def download_tess_kaggle(output_dir="./data/TESS"):
    """
    Provide instructions for Kaggle download since direct download requires authentication.
    Alternative: Use a public mirror or the user's own download.
    """
    output_path = Path(output_dir)
    
    print("=" * 60)
    print("TESS Dataset Download Instructions")
    print("=" * 60)
    print()
    print("The TESS dataset needs to be downloaded from Kaggle:")
    print()
    print("1. Visit: https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess")
    print("2. Click 'Download' (requires free Kaggle account)")
    print("3. Extract the ZIP file to:", output_path.absolute())
    print()
    print("Expected folder structure after extraction:")
    print("  data/TESS/")
    print("  ├── OAF_angry/")
    print("  ├── OAF_disgust/")
    print("  ├── OAF_Fear/")
    print("  ├── OAF_Happy/")
    print("  ├── OAF_neutral/")
    print("  ├── OAF_Pleasant_surprise/")
    print("  ├── OAF_Sad/")
    print("  ├── YAF_angry/")
    print("  └── ... (14 folders total)")
    print()
    
    return False


def create_sample_dataset(output_dir="./data/TESS"):
    """
    Create a small sample dataset for testing the pipeline.
    This uses synthesized audio for demonstration purposes.
    """
    import numpy as np
    try:
        import soundfile as sf
    except ImportError:
        print("Please install soundfile: pip install soundfile")
        return False
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'ps', 'sad']
    speakers = ['OAF', 'YAF']
    words = ['back', 'bar', 'base', 'bath', 'bean']
    
    sr = 22050
    duration = 1.5  # seconds
    
    print("Creating sample dataset for testing...")
    
    for speaker in speakers:
        for emotion in emotions:
            folder = output_path / f"{speaker}_{emotion}"
            folder.mkdir(exist_ok=True)
            
            for i, word in enumerate(words):
                # Generate synthetic audio (simple tone with noise)
                t = np.linspace(0, duration, int(sr * duration))
                
                # Different frequencies for different emotions (for demo variety)
                freq_map = {
                    'angry': 400, 'disgust': 350, 'fear': 500,
                    'happy': 450, 'neutral': 300, 'ps': 550, 'sad': 250
                }
                freq = freq_map[emotion] + i * 20
                
                # Generate audio signal
                audio = 0.3 * np.sin(2 * np.pi * freq * t)
                audio += 0.1 * np.random.randn(len(audio))  # Add noise
                audio = audio * np.hanning(len(audio))  # Apply envelope
                audio = np.clip(audio, -1, 1).astype(np.float32)
                
                filepath = folder / f"{speaker}_{word}_{emotion}.wav"
                sf.write(str(filepath), audio, sr)
            
            print(f"  Created {folder.name}/")
    
    total_files = len(emotions) * len(speakers) * len(words)
    print(f"\n✓ Created {total_files} sample audio files in {output_path}")
    print("\nNote: This is synthetic data for testing only.")
    print("For real results, download the actual TESS dataset from Kaggle.")
    
    return True


def check_and_setup_dataset(data_dir="./data/TESS"):
    """Check if dataset exists, if not create sample data."""
    data_path = Path(data_dir)
    
    # Check for existing data
    if data_path.exists():
        wav_files = list(data_path.rglob("*.wav"))
        if len(wav_files) >= 100:
            print(f"✓ Found {len(wav_files)} audio files in {data_path}")
            return True
    
    print(f"Dataset not found at {data_path}")
    print("\nWould you like to:")
    print("1. Create a sample dataset for testing (recommended for quick demo)")
    print("2. Get instructions to download the real dataset")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == "1":
        return create_sample_dataset(data_dir)
    else:
        download_tess_kaggle(data_dir)
        return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Setup TESS dataset")
    parser.add_argument("--output_dir", type=str, default="./data/TESS",
                       help="Output directory for dataset")
    parser.add_argument("--sample", action="store_true",
                       help="Create sample dataset for testing")
    
    args = parser.parse_args()
    
    if args.sample:
        create_sample_dataset(args.output_dir)
    else:
        check_and_setup_dataset(args.output_dir)
