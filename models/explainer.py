"""Explainable attention mechanism for feature attribution."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ExplainableAttention(nn.Module):
    """Generates human-readable feature attribution scores for each prediction.
    
    A clinician can see: 'This anxiety prediction is 40% driven by declining
    sleep quality and 35% by reduced social interaction.'
    """

    def __init__(self, hidden_dim, num_features):
        super().__init__()
        self.feature_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_features),
        )
        self.feature_names = None  # Set during initialization

    def forward(self, fused_repr):
        """
        Args:
            fused_repr: (batch, seq_len, hidden_dim)
        Returns:
            pooled: (batch, hidden_dim) — attention-weighted representation
            attributions: (batch, num_features) — normalized feature importance scores
        """
        # Compute per-feature attention scores
        attn_scores = self.feature_attn(fused_repr)  # (batch, seq_len, num_features)
        attn_weights = F.softmax(attn_scores.mean(dim=1), dim=-1)  # (batch, num_features)

        # Temporal attention pooling
        temporal_weights = attn_scores.mean(dim=-1, keepdim=True)  # (batch, seq_len, 1)
        temporal_weights = F.softmax(temporal_weights, dim=1)
        pooled = (fused_repr * temporal_weights).sum(dim=1)  # (batch, hidden_dim)

        return pooled, attn_weights

    def get_explanation(self, attributions, feature_names=None):
        """Convert attribution tensor to human-readable explanation."""
        names = feature_names or self.feature_names or [f"feature_{i}" for i in range(attributions.shape[-1])]
        explanations = []
        for attr in attributions:
            sorted_idx = attr.argsort(descending=True)
            parts = []
            for idx in sorted_idx[:5]:  # Top 5 features
                pct = attr[idx].item() * 100
                if pct > 5:  # Only show features contributing >5%
                    parts.append(f"{names[idx]}: {pct:.1f}%")
            explanations.append(", ".join(parts))
        return explanations
