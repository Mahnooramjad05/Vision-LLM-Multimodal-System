import torch
import torch.nn as nn

class VisualProjection(nn.Module):
    def __init__(self, vision_dim=768, llm_dim=4096):
        super().__init__()
        # Projects vision features to LLM embedding dimension
        self.proj = nn.Sequential(
            nn.Linear(vision_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim)
        )

    def forward(self, visual_features):
        # [batch, seq_len, vision_dim] -> [batch, seq_len, llm_dim]
        return self.proj(visual_features)

class MultimodalFusion(nn.Module):
    def __init__(self, vision_dim=768, llm_dim=4096):
        super().__init__()
        self.projection = VisualProjection(vision_dim, llm_dim)

    def fuse(self, text_embeddings, visual_embeddings):
        # Projected visual features
        projected_vision = self.projection(visual_embeddings)
        
        # Concatenate early (simple fusion)
        # [batch, text_seq + vision_seq, llm_dim]
        fused = torch.cat([projected_vision, text_embeddings], dim=1)
        return fused
