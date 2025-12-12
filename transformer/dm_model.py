# dm_model.py

import torch
import torch.nn as nn

class DMTransformer(nn.Module):
    def __init__(self, in_dim=5, d_model=128, n_classes=4):
        super().__init__()

        self.embed = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, d_model)
        )

        # Batch_first=False par défaut pour Transformer (Seq, Batch, Feature)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=2, # Augmenté à 2 pour la stabilité
            dim_feedforward=256,
            activation="relu"
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        # x shape: (Batch, Features)
        x = self.embed(x)
        x = x.unsqueeze(0)    # Devient (1, Batch, d_model) car seq_len=1
        x = self.encoder(x)
        x = x.squeeze(0)      # Revient à (Batch, d_model)
        return self.head(x)