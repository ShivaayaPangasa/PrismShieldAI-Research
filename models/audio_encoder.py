import torch
import torch.nn as nn

from transformers import Wav2Vec2Model


class AudioEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.backbone = Wav2Vec2Model.from_pretrained(
            "facebook/wav2vec2-base"
        )

        # Freeze Wav2Vec2 initially
        for param in self.backbone.parameters():
            param.requires_grad = False

        hidden_size = self.backbone.config.hidden_size

        self.projection = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(512, 256),
        )

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, 2),
        )

    # ------------------------------------------------------
    # AUDIO FEATURE EXTRACTION AND MASKED MEAN POOLING
    # ------------------------------------------------------

    def _extract_projected_embedding(
        self,
        input_values,
        attention_mask=None,
    ):

        # Wav2Vec2-base uses group normalization.
        # Therefore, do NOT pass attention_mask to its backbone.

        outputs = self.backbone(
            input_values=input_values
        )

        hidden = outputs.last_hidden_state

        # Use the original audio mask only for pooling.
        if attention_mask is not None:

            feature_mask = (
                self.backbone._get_feature_vector_attention_mask(
                    hidden.shape[1],
                    attention_mask
                )
            )

            feature_mask = feature_mask.unsqueeze(-1).to(
                dtype=hidden.dtype
            )

            pooled = (hidden * feature_mask).sum(dim=1)

            pooled = pooled / feature_mask.sum(dim=1).clamp_min(1.0)

        else:

            pooled = hidden.mean(dim=1)

        embedding = self.projection(pooled)

        return embedding

    # ------------------------------------------------------
    # FORWARD
    # ------------------------------------------------------

    def forward(
        self,
        input_values,
        attention_mask=None,
    ):

        embedding = self._extract_projected_embedding(
            input_values,
            attention_mask
        )

        logits = self.classifier(embedding)

        return logits, embedding

    # ------------------------------------------------------
    # EXTRACT EMBEDDING
    # ------------------------------------------------------

    def extract_embedding(
        self,
        input_values,
        attention_mask=None,
    ):

        embedding = self._extract_projected_embedding(
            input_values,
            attention_mask
        )

        return nn.functional.normalize(
            embedding,
            p=2,
            dim=1
        )