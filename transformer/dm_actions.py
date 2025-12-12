# dm_actions.py
# author : Cédric GAUTHERET

import numpy as np

def reconstruct_action(pos_now, pos_next):
    dx = pos_next[0] - pos_now[0]
    dy = pos_next[1] - pos_now[1]
    dist = np.hypot(dx, dy)

    if dist < 1e-4:
        return 0  # w=idle forward

    angle = np.degrees(np.arctan2(dy, dx)) % 360

    # 0 = w (forward), 1 = a (left), 2 = s (backward), 3 = d (right)
    if 45 <= angle < 135:
        return 1  # a = gauche
    elif 135 <= angle < 225:
        return 2  # s = arrière
    elif 225 <= angle < 315:
        return 3  # d = droite
    else:
        return 0  # w = avant