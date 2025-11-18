# dm_inference.py

import torch
import time
import numpy as np
import cv2
from mss import mss
import pyautogui

from dm_model import DMTransformer

# === CONFIG ===
MINIMAP = {"left": 1700, "top": 100, "width": 220, "height": 220}
PLAYER_ICON = "player_icon.png"
MAX_REPETITION = 5      # anti-spam
SLEEP_KEY = 0.05        # délai entre keyDown/keyUp
SLEEP_LOOP = 0.015      # délai de la boucle principale (~66 FPS)

# Initialisation PyAutoGUI
pyautogui.FAILSAFE = False

# Charger le modèle
model = DMTransformer()
model.load_state_dict(torch.load("dm_model.pt", weights_only=True))
model.eval()

# Charger template joueur
template = cv2.imread(PLAYER_ICON)

# Variables globales
last_action = None
same_action_counter = 0

# Mapping des actions
KEY_MAPPING = ["d", "d", "z", "z", "z", "z", "q", "q", "q", "s", "s", "s", "s", "d", "d", "d"]

# === FONCTIONS ===
def press(action: int):
    """
    Presse une touche correspondant à l'action.
    """
    global last_action, same_action_counter

    # Anti-spam : ignorer si même action répétée trop souvent
    if action == last_action:
        same_action_counter += 1
        if same_action_counter > MAX_REPETITION:
            return
    else:
        same_action_counter = 0

    last_action = action

    # Récupérer la touche à presser
    direction = action // 3
    key = KEY_MAPPING[direction]

    print(key)

    pyautogui.keyDown(key)
    time.sleep(SLEEP_KEY)
    pyautogui.keyUp(key)

def get_player_minimap_pos():
    """
    Capture la minimap et trouve la position du joueur via template matching.
    """
    with mss() as sct:
        img = np.array(sct.grab(MINIMAP))[:, :, :3]

    res = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
    _, _, _, p = cv2.minMaxLoc(res)
    return p[0], p[1]

def build_features(x: int, y: int):
    """
    Construire un vecteur de features pour le modèle.
    """
    return torch.tensor([[x, y, 0, 100, 0]], dtype=torch.float32)

# === BOUCLE PRINCIPALE ===
if __name__ == "__main__":
    print("[INFO] Lancement de l'agent CS2...")

    while True:
        try:
            # Récupérer la position du joueur
            x, y = get_player_minimap_pos()

            # Construire les features et passer au modèle
            feats = build_features(x, y)
            with torch.no_grad():
                logits = model(feats)
                action = torch.argmax(logits, dim=1).item()

            # Appliquer l'action
            press(action)

            # Attendre avant la prochaine itération
            time.sleep(SLEEP_LOOP)

        except KeyboardInterrupt:
            print("[INFO] Arrêt de l'agent.")
            break

        except Exception as e:
            print(f"[ERROR] {e}")
            time.sleep(0.1)