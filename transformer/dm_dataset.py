# dm_dataset.py

# dataset : CSKnows

from torch.utils.data import Dataset
import torch
import h5py
from dm_features import extract_dm_features
from dm_actions import reconstruct_action

class DeathmatchDataset(Dataset):
    def __init__(self, path, player="CT 0"):
        self.h5 = h5py.File(path, "r")
        self.data = self.h5["data"]
        self.N = len(self.data["game tick number"])
        self.player = player

    def __len__(self):
        return self.N - 1

    def __getitem__(self, idx):
        f0 = extract_dm_features(self.data, idx, self.player)
        f1 = extract_dm_features(self.data, idx+1, self.player)

        action = reconstruct_action(f0[:3], f1[:3])

        return {
            "tokens": torch.tensor(f0, dtype=torch.float32),
            "target": torch.tensor(action, dtype=torch.long)
        }