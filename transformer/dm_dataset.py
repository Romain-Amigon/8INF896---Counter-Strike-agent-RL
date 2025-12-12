# dm_dataset.py
# author : Cédric GAUTHERET

# dataset : CSKnows

import torch
from torch.utils.data import Dataset
import h5py
import numpy as np
from dm_features import extract_dm_features
from dm_actions import reconstruct_action

class DeathmatchDataset(Dataset):
    def __init__(self, path, player="CT 0"):
        self.path = path
        self.player = player
        # on ouvre juste pour lire la taille, puis on ferme
        with h5py.File(path, "r") as f:
            self.N = len(f["data"]["game tick number"])
        self.h5 = None
        self.data = None

    def __len__(self):
        # on a besoin de t et t+1, donc N-1 transitions
        return self.N - 1

    def __getitem__(self, idx):
        if self.h5 is None:
            self.h5 = h5py.File(self.path, "r")
            self.data = self.h5["data"]

        # extraction des features au temps t et t+1
        f0 = extract_dm_features(self.data, idx, self.player)
        f1 = extract_dm_features(self.data, idx+1, self.player)

        # reconstruction de l'action (la cible)
        action = reconstruct_action(f0[:3], f1[:3])

        return {
            "tokens": torch.tensor(f0, dtype=torch.float32),
            "target": torch.tensor(action, dtype=torch.long)
        }