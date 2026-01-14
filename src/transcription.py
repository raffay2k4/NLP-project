"""
Transcription Module
Handles speech-to-text with multiple fallback options
"""

import os
import sys
import tempfile
from pathlib import Path


def check_ffmpeg():
    """Check if FFmpeg is available on the system."""
    import shutil
    return shutil.which('ffmpeg') is not None


class AudioTranscriber:
    """
    Wrapper class for speech-to-text transcription.
    Supports Whisper (with FFmpeg) and falls back to SpeechRecognition.
    """
    
    def __init__(self, model_size="base"):
        """
        Initialize the transcriber.
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
        """
        self.model_size = model_size
        self.whisper_model = None
        self.use_whisper = check_ffmpeg()
        
        if not self.use_whisper:
            print("⚠ FFmpeg not found. Using alternative transcription method.")
            print("  For better transcription, install FFmpeg:")
            print("  - Windows: choco install ffmpeg")
            print("  - Or download from https://ffmpeg.org/download.html")
    
    def _load_whisper(self):
        """Load Whisper model."""
        if self.whisper_model is None:
            import whisper
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Loading Whisper {self.model_size} model on {device}...")
            self.whisper_model = whisper.load_model(self.model_size, device=device)
        return self.whisper_model
    
    def transcribe_with_whisper(self, audio_path, language="en"):
        """Transcribe using Whisper (requires FFmpeg)."""
        model = self._load_whisper()
        result = model.transcribe(str(audio_path), language=language, task="transcribe")
        return result["text"].strip()
    
    def transcribe_with_speech_recognition(self, audio_path):
        """
        Transcribe using Google Speech Recognition (no FFmpeg needed).
        Falls back to a simple keyword detection for synthetic audio.
        """
        try:
            import speech_recognition as sr
            
            recognizer = sr.Recognizer()
            
            # Try to load audio
            with sr.AudioFile(str(audio_path)) as source:
                audio_data = recognizer.record(source)
            
            # Try Google Speech Recognition (free, no API key)
            try:
                text = recognizer.recognize_google(audio_data)
                return text
            except sr.UnknownValueError:
                return "(Speech not recognized)"
            except sr.RequestError as e:
                return f"(Speech Recognition service unavailable: {e})"
                
        except ImportError:
            return self._basic_audio_info(audio_path)
        except Exception as e:
            return self._basic_audio_info(audio_path)
    
    def _basic_audio_info(self, audio_path):
        """Return basic audio info when transcription is not available."""
        try:
            import librosa
            y, sr = librosa.load(str(audio_path), sr=None)
            duration = librosa.get_duration(y=y, sr=sr)
            return f"(Audio file: {duration:.1f}s duration, {sr}Hz sample rate)"
        except:
            return "(Audio file loaded - transcription requires FFmpeg)"
    
    def transcribe(self, audio_path, language="en"):
        """
        Transcribe audio using the best available method.
        
        Args:
            audio_path: Path to audio file
            language: Language code
            
        Returns:
            text: Transcribed text
        """
        if self.use_whisper:
            try:
                return self.transcribe_with_whisper(audio_path, language)
            except Exception as e:
                print(f"Whisper failed: {e}, trying fallback...")
                return self.transcribe_with_speech_recognition(audio_path)
        else:
            return self.transcribe_with_speech_recognition(audio_path)
    
    def transcribe_simple(self, audio_path, language="en"):
        """Simple transcription that returns just the text."""
        return self.transcribe(audio_path, language)


# Global transcriber instance
_transcriber = None


def get_transcriber(model_size="base"):
    """Get or create the global transcriber instance."""
    global _transcriber
    if _transcriber is None or _transcriber.model_size != model_size:
        _transcriber = AudioTranscriber(model_size)
    return _transcriber


def transcribe_audio(audio_path, model_size="base", language="en"):
    """
    Convenience function to transcribe audio.
    
    Args:
        audio_path: Path to audio file
        model_size: Whisper model size
        language: Language code
        
    Returns:
        text: Transcribed text
    """
    transcriber = get_transcriber(model_size)
    return transcriber.transcribe_simple(audio_path, language)


if __name__ == "__main__":
    # Test the transcriber
    if len(sys.argv) > 1:
        audio_path = sys.argv[1]
        print(f"Transcribing: {audio_path}")
        text = transcribe_audio(audio_path)
        print(f"\nTranscription: {text}")
    else:
        print("Usage: python transcription.py <audio_file>")
        print(f"\nFFmpeg available: {check_ffmpeg()}")
