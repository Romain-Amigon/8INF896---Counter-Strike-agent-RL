# dm_features.py

import numpy as np

def extract_dm_features(data, idx, player="CT 0"):

    px = data[f"player pos {player} x"][idx]
    py = data[f"player pos {player} y"][idx]
    pz = data[f"player pos {player} z"][idx]

    hp = data[f"player health {player}"][idx]
    duck = data[f"player ducking {player}"][idx]

    # 5 features seulement
    return np.array([px, py, pz, hp, duck], dtype=np.float32)