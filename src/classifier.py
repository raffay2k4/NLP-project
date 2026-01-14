"""
CNN Classifier Module
Defines the neural network architecture for emotion classification from spectrograms
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EmotionCNN(nn.Module):
    """
    Convolutional Neural Network for emotion classification from mel spectrograms.
    
    Architecture:
    - 3 Convolutional blocks with BatchNorm and MaxPool
    - 2 Fully connected layers with Dropout
    - Output: 7 emotion classes
    """
    
    def __init__(self, num_classes=7, input_channels=1, input_height=128, input_width=128):
        super(EmotionCNN, self).__init__()
        
        self.num_classes = num_classes
        
        # Convolutional Block 1
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        # Convolutional Block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # Convolutional Block 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # Convolutional Block 4
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2, 2)
        
        # Calculate flattened size after convolutions
        # Input: (128, 128) -> after 4 pooling layers: (8, 8)
        self.flat_size = 256 * 8 * 8
        
        # Fully connected layers
        self.dropout1 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(self.flat_size, 512)
        self.dropout2 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_classes)
        
    def forward(self, x):
        # Conv Block 1
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        
        # Conv Block 2
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        
        # Conv Block 3
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        
        # Conv Block 4
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        
        # Flatten
        x = x.view(-1, self.flat_size)
        
        # Fully connected layers
        x = self.dropout1(x)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x
    
    def predict_proba(self, x):
        """Get probability distribution over classes."""
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
        return probs
    
    def predict(self, x):
        """Get predicted class."""
        probs = self.predict_proba(x)
        return torch.argmax(probs, dim=1)


class EmotionClassifier:
    """
    Wrapper class for the emotion classifier with convenient methods for inference.
    """
    
    def __init__(self, model_path=None, device=None):
        """
        Initialize the classifier.
        
        Args:
            model_path: Path to saved model weights
            device: Device to use (cuda/cpu)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
            
        self.model = EmotionCNN(num_classes=7)
        self.model.to(self.device)
        
        if model_path:
            self.load(model_path)
            
        self.model.eval()
        
        # Emotion labels
        self.emotion_names = {
            0: 'Angry',
            1: 'Disgust',
            2: 'Fear',
            3: 'Happy',
            4: 'Pleasant Surprise',
            5: 'Sad',
            6: 'Neutral'
        }
    
    def load(self, model_path):
        """Load model weights from file."""
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        print(f"Model loaded from {model_path}")
    
    def save(self, model_path):
        """Save model weights to file."""
        torch.save(self.model.state_dict(), model_path)
        print(f"Model saved to {model_path}")
    
    def classify(self, spectrogram):
        """
        Classify emotion from a mel spectrogram.
        
        Args:
            spectrogram: Numpy array of shape (n_mels, time) or (1, n_mels, time)
            
        Returns:
            emotion: Predicted emotion string
            confidence: Confidence score
            all_probs: Dictionary of all emotion probabilities
        """
        import numpy as np
        
        # Prepare input
        if isinstance(spectrogram, np.ndarray):
            spectrogram = torch.FloatTensor(spectrogram)
        
        # Add batch and channel dimensions if needed
        if spectrogram.dim() == 2:
            spectrogram = spectrogram.unsqueeze(0).unsqueeze(0)
        elif spectrogram.dim() == 3:
            spectrogram = spectrogram.unsqueeze(0)
        
        spectrogram = spectrogram.to(self.device)
        
        # Get predictions
        with torch.no_grad():
            probs = self.model.predict_proba(spectrogram)
        
        probs = probs.cpu().numpy()[0]
        predicted_class = int(np.argmax(probs))
        confidence = float(probs[predicted_class])
        
        # Create probability dictionary
        all_probs = {self.emotion_names[i]: float(probs[i]) for i in range(len(probs))}
        
        return self.emotion_names[predicted_class], confidence, all_probs


def get_model_summary(model):
    """Print model architecture summary."""
    print("=" * 60)
    print("Emotion Classification CNN Architecture")
    print("=" * 60)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(model)
    print("=" * 60)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("=" * 60)


if __name__ == "__main__":
    # Test the model
    model = EmotionCNN()
    get_model_summary(model)
    
    # Test forward pass
    x = torch.randn(1, 1, 128, 128)
    output = model(x)
    print(f"\nTest input shape: {x.shape}")
    print(f"Test output shape: {output.shape}")
