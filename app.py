"""
Audio Emotion Classifier - Gradio Interface
A complete web interface for emotion classification from speech audio
"""

import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
import gradio as gr

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.audio_processing import (
    load_audio, 
    audio_to_mel_spectrogram, 
    process_audio_file,
    spectrogram_to_audio,
    spectrogram_to_audio_from_stft,
    create_spectrogram_image,
    save_audio,
    SAMPLE_RATE
)
from src.classifier import EmotionClassifier, EmotionCNN
from src.transcription import transcribe_audio, get_transcriber


# Global model instances
classifier = None
transcriber = None

# Model path
MODEL_PATH = Path(__file__).parent / "models" / "emotion_classifier.pth"

# Emotion emoji mapping
EMOTION_EMOJIS = {
    'Angry': '😠',
    'Disgust': '🤢',
    'Fear': '😨',
    'Happy': '😊',
    'Pleasant Surprise': '😲',
    'Sad': '😢',
    'Neutral': '😐'
}


def load_models():
    """Load the classifier and transcriber models."""
    global classifier, transcriber
    
    if classifier is None:
        if MODEL_PATH.exists():
            classifier = EmotionClassifier(model_path=str(MODEL_PATH))
            print("✓ Emotion classifier loaded")
        else:
            print(f"⚠ Model not found at {MODEL_PATH}")
            print("  Please train the model first using: python src/train.py")
            # Create a dummy classifier for demo purposes
            classifier = EmotionClassifier()
            print("  Using untrained model for demo")
    
    if transcriber is None:
        transcriber = get_transcriber(model_size="base")
        print("✓ Transcriber ready")
    
    return classifier, transcriber


def process_audio(audio_input):
    """
    Main processing function for the Gradio interface.
    
    Args:
        audio_input: Audio file path from Gradio
        
    Returns:
        spectrogram_image: Path to spectrogram visualization
        emotion_result: Detected emotion with confidence
        transcription: Transcribed text
        reconstructed_audio: Tuple of (sample_rate, audio_array) for reconstructed audio
        confidence_plot: Confidence scores for all emotions
    """
    if audio_input is None:
        return None, "Please upload or record an audio file", "", None, None
    
    try:
        # Load models
        clf, trans = load_models()
        
        # Load audio
        y, sr = load_audio(audio_input)
        
        # Generate mel spectrogram
        mel_spec_db = audio_to_mel_spectrogram(y, sr)
        
        # Create spectrogram visualization
        spec_image_path = create_spectrogram_image(mel_spec_db, sr)
        
        # Process for classification (fixed size)
        mel_spec_normalized = process_audio_file(audio_input)
        
        # Classify emotion
        emotion, confidence, all_probs = clf.classify(mel_spec_normalized)
        emoji = EMOTION_EMOJIS.get(emotion, '🎵')
        
        emotion_result = f"{emoji} **{emotion}** ({confidence*100:.1f}% confidence)"
        
        # Transcribe audio
        try:
            transcription = transcribe_audio(audio_input, model_size="base")
            if not transcription.strip():
                transcription = "(No speech detected)"
        except Exception as e:
            transcription = f"(Transcription error: {str(e)})"
        
        # Reconstruct audio from spectrogram using STFT method for better quality
        y_reconstructed = spectrogram_to_audio_from_stft(audio_input, sr)
        
        # Save reconstructed audio to temp file
        temp_audio = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        save_audio(y_reconstructed, sr, temp_audio.name)
        
        # Create confidence plot data
        emotions = list(all_probs.keys())
        confidences = [all_probs[e] * 100 for e in emotions]
        
        return (
            spec_image_path,
            emotion_result,
            transcription,
            temp_audio.name,
            (emotions, confidences)
        )
        
    except Exception as e:
        import traceback
        error_msg = f"Error processing audio: {str(e)}\n{traceback.format_exc()}"
        print(error_msg)
        return None, f"Error: {str(e)}", "", None, None


def create_confidence_plot(data):
    """Create a bar plot of emotion confidence scores."""
    import matplotlib.pyplot as plt
    
    if data is None:
        return None
    
    emotions, confidences = data
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 4))
    
    # Colors based on confidence
    colors = ['#FF6B6B' if c == max(confidences) else '#4ECDC4' for c in confidences]
    
    # Create horizontal bar chart
    bars = ax.barh(emotions, confidences, color=colors)
    
    # Add percentage labels
    for bar, conf in zip(bars, confidences):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, 
                f'{conf:.1f}%', va='center', fontsize=10)
    
    ax.set_xlim(0, 110)
    ax.set_xlabel('Confidence (%)')
    ax.set_title('Emotion Detection Confidence')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    # Save to temp file
    temp_path = tempfile.mktemp(suffix='.png')
    plt.savefig(temp_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return temp_path


def process_and_display(audio_input):
    """Wrapper function that returns all display components."""
    spec_img, emotion, transcription, reconstructed_audio, conf_data = process_audio(audio_input)
    conf_plot = create_confidence_plot(conf_data)
    return spec_img, emotion, transcription, reconstructed_audio, conf_plot


# Custom CSS for modern dark theme
CUSTOM_CSS = """
.gradio-container {
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
}

.main-title {
    text-align: center;
    margin-bottom: 1rem;
}

.info-box {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 12px;
    padding: 20px;
    color: white;
    margin-bottom: 20px;
}

.result-box {
    background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    border-radius: 12px;
    padding: 15px;
    color: white;
    font-size: 1.2em;
    text-align: center;
}

.footer {
    text-align: center;
    margin-top: 20px;
    color: #888;
    font-size: 0.9em;
}

/* Audio player styling */
audio {
    width: 100%;
    border-radius: 8px;
}
"""


def create_interface():
    """Create the Gradio interface."""
    
    with gr.Blocks(css=CUSTOM_CSS, title="Audio Emotion Classifier", theme=gr.themes.Soft()) as app:
        
        # Header
        gr.HTML("""
            <div style="text-align: center; padding: 20px;">
                <h1 style="font-size: 2.5em; margin-bottom: 5px;">
                    🎤 Audio Emotion Classifier
                </h1>
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                            display: inline-block; padding: 8px 20px; border-radius: 20px; 
                            margin: 10px 0;">
                    <span style="color: white; font-weight: bold; font-size: 1.1em;">
                        📊 Model Accuracy: 99.79%
                    </span>
                </div>
                <p style="color: #666; font-size: 1.1em; margin-top: 10px;">
                    Upload or record audio to detect emotions, view spectrogram, 
                    get transcription, and hear reconstructed audio
                </p>
            </div>
        """)
        
        with gr.Row():
            # Left column - Input
            with gr.Column(scale=1):
                gr.HTML("<h3>📤 Input Audio</h3>")
                audio_input = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="Upload or Record Audio"
                )
                
                analyze_btn = gr.Button(
                    "🔍 Analyze Audio", 
                    variant="primary",
                    size="lg"
                )
                
                gr.HTML("""
                    <div style="margin-top: 15px; padding: 15px; background: #f0f4f8; border-radius: 8px;">
                        <h4 style="margin: 0 0 10px 0;">📊 Supported Emotions:</h4>
                        <p style="margin: 0; font-size: 0.95em;">
                            😠 Angry • 🤢 Disgust • 😨 Fear • 😊 Happy<br>
                            😲 Pleasant Surprise • 😢 Sad • 😐 Neutral
                        </p>
                    </div>
                """)
            
            # Right column - Results
            with gr.Column(scale=2):
                gr.HTML("<h3>📈 Results</h3>")
                
                with gr.Row():
                    with gr.Column():
                        emotion_output = gr.Markdown(
                            value="*Upload audio to detect emotion*",
                            label="Detected Emotion"
                        )
                        
                        transcription_output = gr.Textbox(
                            label="📝 Transcription",
                            placeholder="Speech transcription will appear here...",
                            lines=2,
                            interactive=False
                        )
                
                with gr.Row():
                    with gr.Column():
                        spectrogram_output = gr.Image(
                            label="🎵 Mel Spectrogram",
                            type="filepath"
                        )
                    
                    with gr.Column():
                        confidence_output = gr.Image(
                            label="📊 Confidence Scores",
                            type="filepath"
                        )
                
                with gr.Row():
                    reconstructed_audio = gr.Audio(
                        label="🔊 Reconstructed Audio (from Spectrogram)",
                        type="filepath"
                    )
        
        # Footer
        gr.HTML("""
            <div style="text-align: center; margin-top: 30px; padding: 20px; border-top: 1px solid #eee;">
                <p style="color: #888; font-size: 0.9em;">
                    Built with 🎯 TESS Dataset | 🧠 PyTorch CNN | 🗣️ OpenAI Whisper | 🎨 Gradio
                </p>
                <p style="color: #aaa; font-size: 0.8em;">
                    NLP Course Project - Audio Emotion Classification
                </p>
            </div>
        """)
        
        # Event handlers
        analyze_btn.click(
            fn=process_and_display,
            inputs=[audio_input],
            outputs=[
                spectrogram_output,
                emotion_output,
                transcription_output,
                reconstructed_audio,
                confidence_output
            ]
        )
        
        # Also trigger on audio upload/record
        audio_input.change(
            fn=process_and_display,
            inputs=[audio_input],
            outputs=[
                spectrogram_output,
                emotion_output,
                transcription_output,
                reconstructed_audio,
                confidence_output
            ]
        )
    
    return app


def main():
    """Main entry point."""
    print("=" * 60)
    print("🎤 Audio Emotion Classifier")
    print("=" * 60)
    
    # Check if model exists
    if not MODEL_PATH.exists():
        print(f"\n⚠ Warning: Trained model not found at {MODEL_PATH}")
        print("  The classifier will use random weights.")
        print("  To train the model, run: python src/train.py --data_dir ./data/TESS")
    
    # Pre-load models
    print("\nLoading models...")
    load_models()
    
    # Create and launch interface
    print("\nStarting Gradio interface...")
    app = create_interface()
    app.launch(
        share=False,
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True
    )


if __name__ == "__main__":
    main()
