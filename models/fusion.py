"""Multimodal cross-attention fusion module."""
import torch
import torch.nn as nn


class CrossAttentionFusion(nn.Module):
    """Fuses wearable and behavioral modalities using cross-attention.
    
    Learns dynamic importance weights across modalities — during sleep,
    wearable data dominates; during social interactions, behavioral data
    takes priority.
    """

    def __init__(self, wearable_dim, behavioral_dim, hidden_dim=128, num_heads=4, dropout=0.1):
        super().__init__()
        self.proj_w = nn.Linear(wearable_dim, hidden_dim)
        self.proj_b = nn.Linear(behavioral_dim, hidden_dim)
        self.cross_attn_w2b = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn_b2w = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, wearable, behavioral):
        """
        Args:
            wearable: (batch, seq_len, wearable_dim) — HR, EDA, accelerometer
            behavioral: (batch, seq_len, behavioral_dim) — app usage, sleep, social
        Returns:
            fused: (batch, seq_len, hidden_dim)
            attn_weights: dict of attention weights for explainability
        """
        w = self.proj_w(wearable)
        b = self.proj_b(behavioral)

        # Cross-attention: each modality attends to the other
        w_attended, attn_w2b = self.cross_attn_w2b(w, b, b)
        b_attended, attn_b2w = self.cross_attn_b2w(b, w, w)

        # Gated fusion — learn how much of each modality to use
        combined = torch.cat([w_attended, b_attended], dim=-1)
        gate_weights = self.gate(combined)
        fused = gate_weights * w_attended + (1 - gate_weights) * b_attended
        fused = self.norm(fused)

        return fused, {"w2b": attn_w2b, "b2w": attn_b2w, "gate": gate_weights}
