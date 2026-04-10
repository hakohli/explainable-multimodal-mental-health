"""Full framework: Multimodal Fusion + Explainable Attention + Adaptive Feedback."""
import torch
import torch.nn as nn

from models.fusion import CrossAttentionFusion
from models.explainer import ExplainableAttention


class MentalHealthFramework(nn.Module):
    """Explainable multimodal AI framework for mental health risk prediction.
    
    Combines:
    1. Cross-attention multimodal fusion (wearable + behavioral)
    2. Explainable attention for feature attribution
    3. Adaptive feedback optimization for personalization
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Temporal encoders for each modality
        self.wearable_encoder = nn.GRU(
            config["wearable_dim"], config["hidden_dim"] // 2,
            num_layers=2, batch_first=True, bidirectional=True, dropout=config.get("dropout", 0.1),
        )
        self.behavioral_encoder = nn.GRU(
            config["behavioral_dim"], config["hidden_dim"] // 2,
            num_layers=2, batch_first=True, bidirectional=True, dropout=config.get("dropout", 0.1),
        )

        # Multimodal fusion
        self.fusion = CrossAttentionFusion(
            config["hidden_dim"], config["hidden_dim"],
            config["hidden_dim"], config.get("num_heads", 4),
        )

        # Explainable attention
        self.explainer = ExplainableAttention(config["hidden_dim"], config["num_features"])
        self.explainer.feature_names = config.get("feature_names")

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(config["hidden_dim"], config["hidden_dim"] // 2),
            nn.ReLU(),
            nn.Dropout(config.get("dropout", 0.1)),
            nn.Linear(config["hidden_dim"] // 2, config["num_classes"]),
        )

        # Adaptive feedback: learnable per-user bias (populated during adaptation)
        self.user_bias = nn.ParameterDict()

    def forward(self, wearable, behavioral, user_id=None):
        """
        Args:
            wearable: (batch, seq_len, wearable_dim)
            behavioral: (batch, seq_len, behavioral_dim)
            user_id: optional list of user IDs for personalized adaptation
        Returns:
            dict with logits, attributions, attention_weights, explanations
        """
        # Encode each modality
        w_enc, _ = self.wearable_encoder(wearable)
        b_enc, _ = self.behavioral_encoder(behavioral)

        # Fuse modalities
        fused, attn_weights = self.fusion(w_enc, b_enc)

        # Explainable pooling
        pooled, attributions = self.explainer(fused)

        # Classify
        logits = self.classifier(pooled)

        # Adaptive user bias
        if user_id is not None:
            for i, uid in enumerate(user_id):
                uid_str = str(uid)
                if uid_str in self.user_bias:
                    logits[i] = logits[i] + self.user_bias[uid_str]

        return {
            "logits": logits,
            "attributions": attributions,
            "attention_weights": attn_weights,
            "explanations": self.explainer.get_explanation(attributions),
        }

    def adapt(self, user_id, feedback_signal):
        """Adaptive feedback: update per-user bias from clinician feedback.
        
        Args:
            user_id: user identifier
            feedback_signal: tensor of shape (num_classes,) — clinician correction
        """
        uid_str = str(user_id)
        if uid_str not in self.user_bias:
            self.user_bias[uid_str] = nn.Parameter(torch.zeros(self.config["num_classes"]))
        with torch.no_grad():
            lr = self.config.get("adaptation_lr", 0.01)
            self.user_bias[uid_str].data += lr * feedback_signal
