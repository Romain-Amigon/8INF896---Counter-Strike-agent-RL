# dm_actions.py

import numpy as np

def reconstruct_action(pos_now, pos_next):
    dx = pos_next[0] - pos_now[0]
    dy = pos_next[1] - pos_now[1]
    dist = np.hypot(dx, dy)

    if dist < 1e-4:
        return 0  # idle

    angle = np.degrees(np.arctan2(dy, dx)) % 360
    dir_bin = int(angle // 22.5)  # 0..15

    if dist < 0.3:
        speed_bin = 0
    elif dist < 3.0:
        speed_bin = 1
    else:
        speed_bin = 2

    return dir_bin * 3 + speed_bin