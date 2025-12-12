# dm_features.py
# author : Cédric GAUTHERET

import numpy as np

def extract_dm_features(data, idx, player="CT 0"):

    px = data[f"player pos {player} x"][idx] # position x
    py = data[f"player pos {player} y"][idx] # position y
    pz = data[f"player pos {player} z"][idx] # position z

    hp = data[f"player health {player}"][idx] # health
    duck = data[f"player ducking {player}"][idx] # crouch (0 ou 1)

    return np.array([px, py, pz, hp, duck], dtype=np.float32)