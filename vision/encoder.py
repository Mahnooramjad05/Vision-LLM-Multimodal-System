import torch
import torch.nn as nn
from transformers import CLIPVisionModel, CLIPImageProcessor
from PIL import Image

class VisionEncoder(nn.Module):
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        super().__init__()
        self.encoder = CLIPVisionModel.from_pretrained(model_name)
        self.processor = CLIPImageProcessor.from_pretrained(model_name)
        
        # Freeze vision encoder for efficient multimodal training
        for param in self.encoder.parameters():
            param.requires_grad = False

    def forward(self, image_path: str):
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        
        with torch.no_grad():
            outputs = self.encoder(**inputs)
            
        # [batch_size, sequence_length, hidden_size]
        # We take the pooled output or last hidden state for fusion
        return outputs.last_hidden_state
