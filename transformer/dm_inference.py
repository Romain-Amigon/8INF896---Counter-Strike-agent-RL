import cv2
import numpy as np
from mss import mss
import torch
import time
import pyautogui
from dm_model import DMTransformer

# === CONFIG ===
MINIMAP = {"left": 1700, "top": 100, "width": 220, "height": 220}
FULL_MAP_PNG = "de_dust2_radar.png"
PLAYER_ICON = "player_icon.png"

pyautogui.FAILSAFE = False

# Charger modèle
model = DMTransformer()
model.load_state_dict(torch.load("dm_model.pt", weights_only=True))
model.eval()

# Load static full map
full_map = cv2.imread(FULL_MAP_PNG, cv2.IMREAD_COLOR)
full_h, full_w = full_map.shape[:2]

# Charger template joueur
template = cv2.imread(PLAYER_ICON, cv2.IMREAD_UNCHANGED)
th, tw = template.shape[:2]

# Échelle de conversion map pix → coordonnées monde
WORLD_SCALE = 1.0

def get_minimap(sct):
    raw = sct.grab(MINIMAP)
    img = np.array(raw)[:, :, :3]
    return img

def get_player_angle(minimap):
    res = cv2.matchTemplate(minimap, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < 0.4:
        return None
    px, py = max_loc
    center = (px + tw//2, py + th//2)
    gray = cv2.cvtColor(minimap, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        if cv2.contourArea(cnt) > 50:
            (x, y), (MA, ma), angle = cv2.fitEllipse(cnt)
            return angle
    return None

def match_on_full_map(rotated_minimap):
    res = cv2.matchTemplate(full_map, rotated_minimap, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(res)
    mx, my = max_loc
    px = mx + rotated_minimap.shape[1]//2
    py = my + rotated_minimap.shape[0]//2
    return px, py

with mss() as sct:
    print("[INFO] Début agent...")
    while True:
        try:
            minimap = get_minimap(sct)
            angle = get_player_angle(minimap)
            if angle is None:
                time.sleep(0.02)
                continue

            M = cv2.getRotationMatrix2D((MINIMAP["width"]/2, MINIMAP["height"]/2), -angle, 1)
            rotated = cv2.warpAffine(minimap, M, (MINIMAP["width"], MINIMAP["height"]))

            world_x, world_y = match_on_full_map(rotated)
            print(f"[WORLD] x={world_x:.1f}, y={world_y:.1f}")

            feats = torch.tensor([[world_x, world_y, 0, 100, 0]], dtype=torch.float32)
            with torch.no_grad():
                logits = model(feats)
                action = torch.argmax(logits, dim=1).item()

            pyautogui.keyDown(["w","a","s","d"][action%4])
            pyautogui.keyUp(["w","a","s","d"][action%4])
            time.sleep(0.015)

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(e)
            time.sleep(0.1)