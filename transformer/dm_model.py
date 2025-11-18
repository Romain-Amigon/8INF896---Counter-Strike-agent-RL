# dm_model.py

import torch
import torch.nn as nn

class DMTransformer(nn.Module):
    def __init__(self, in_dim=5, d_model=128, n_classes=48):
        super().__init__()

        self.embed = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, d_model)
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=1,
            dim_feedforward=256,
            activation="relu"
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)

        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        x = self.embed(x)
        x = x.unsqueeze(0)    # (1,B,d)
        x = self.encoder(x)
        x = x.squeeze(0)
        return self.head(x)