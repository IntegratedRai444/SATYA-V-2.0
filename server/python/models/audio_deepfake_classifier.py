"""
Audio Deepfake Detection Model
Custom classification head for deepfake audio detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2Model, Wav2Vec2Config
import logging

logger = logging.getLogger(__name__)

class AudioDeepfakeClassifier(nn.Module):
    """
    Custom audio deepfake classifier using Wav2Vec2 backbone
    with proper deepfake detection head
    """
    
    def __init__(self, num_classes=2, dropout=0.3):
        super().__init__()
        
        # Load pretrained Wav2Vec2 as backbone
        self.wav2vec2 = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        
        # Freeze backbone initially
        for param in self.wav2vec2.parameters():
            param.requires_grad = False
        
        # Custom classification head for deepfake detection
        hidden_size = self.wav2vec2.config.hidden_size
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 4, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize classification head weights"""
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0)
                
    def forward(self, input_values, attention_mask=None):
        """Forward pass"""
        # Extract features from Wav2Vec2
        outputs = self.wav2vec2(input_values, attention_mask=attention_mask)
        
        # Use pooled output (mean pooling over sequence)
        hidden_states = outputs.last_hidden_state
        
        # Global average pooling
        pooled = torch.mean(hidden_states, dim=1)
        
        # Classification
        logits = self.classifier(pooled)
        
        return logits
    
    def unfreeze_backbone(self, unfreeze_layers=2):
        """Unfreeze last few layers of backbone for fine-tuning"""
        layers_to_unfreeze = list(self.wav2vec2.encoder.layers)[-unfreeze_layers:]
        for layer in layers_to_unfreeze:
            for param in layer.parameters():
                param.requires_grad = True
        
        logger.info(f"Unfroze last {unfreeze_layers} layers of Wav2Vec2 backbone")

def create_audio_deepfake_model(pretrained_path=None):
    """Create and optionally load pretrained audio deepfake model"""
    
    try:
        model = AudioDeepfakeClassifier(num_classes=2, dropout=0.3)
        
        if pretrained_path and torch.cuda.is_available():
            checkpoint = torch.load(pretrained_path, map_location='cuda')
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Loaded pretrained model from {pretrained_path}")
        elif pretrained_path:
            checkpoint = torch.load(pretrained_path, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Loaded pretrained model from {pretrained_path} (CPU)")
        else:
            logger.info("Created new audio deepfake model (random initialization)")
        
        return model
        
    except Exception as e:
        logger.error(f"Failed to create audio deepfake model: {e}")
        return None

# Model training utilities
def save_checkpoint(model, optimizer, epoch, loss, path):
    """Save model checkpoint"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)
    logger.info(f"Saved checkpoint to {path}")

def load_checkpoint(model, optimizer, path):
    """Load model checkpoint"""
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    logger.info(f"Loaded checkpoint from {path} (epoch {epoch})")
    return epoch, loss
