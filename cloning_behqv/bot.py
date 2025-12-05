# -*- coding: utf-8 -*-
"""
Created on Fri Nov 28 15:07:13 2025

@author: ramigon
"""

import torch.nn as nn
import torch.nn.functional as F
import torch

H,W=150,280

class CNN(nn.Module):
    def __init__(self, num_move=5, num_vision=3):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.fc = nn.Sequential(
            nn.Linear(64 * (H//4) * (W//4), 128),
            nn.ReLU(),
        )

        # Deux têtes de classification
        self.head_move = nn.Linear(128, num_move)
        self.head_vision = nn.Linear(128, num_vision)

    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(1)
        x = self.fc(x)

        logits_move = self.head_move(x)
        logits_vision = self.head_vision(x)

        return logits_move, logits_vision


num_move=5
num_vision=3
class CNN2(nn.Module):
    def __init__(self, num_move=num_move, num_vision=num_vision):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.fc = nn.Sequential(
            nn.Linear(64 * (H//4) * (W//4), 128),
            nn.ReLU(),
        )
        self.lstm=nn.LSTM(input_size=128, hidden_size=128, num_layers=5, batch_first=True)

        # Deux têtes de classification
        self.head_move = nn.Linear(128, num_move)
        self.head_vision = nn.Linear(128, num_vision)

    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(1)
        x = self.fc(x)

        x=x.unsqueeze(1)
        
        LSTM_OUT,_= self.lstm(x)

        x=LSTM_OUT[:,-1,:]
        
        logits_move = self.head_move(x)
        logits_vision = self.head_vision(x)

        return logits_move, logits_vision

class CNN3(nn.Module):
    def __init__(self, num_move=num_move, num_vision=num_vision):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.fc = nn.Sequential(
            nn.Linear(64 * (H//4) * (W//4),256),
            nn.ReLU(),
        )
        self.lstm=nn.LSTM(input_size=256, hidden_size=512, num_layers=5, batch_first=True)
        self.lstm=nn.LSTM(input_size=256, hidden_size=128, num_layers=5, batch_first=True)

        # Deux têtes de classification
        self.head_move = nn.Linear(128, num_move)
        self.head_vision = nn.Linear(128, num_vision)
        
    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(1)
        x = self.fc(x)

        x=x.unsqueeze(1)
        
        LSTM_OUT,_= self.lstm(x)

        x=LSTM_OUT[:,-1,:]
        
        logits_move = self.head_move(x)
        logits_vision = self.head_vision(x)

        return logits_move, logits_vision
        
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN3().to(device)
weight=torch.load("model_weights.pth", weights_only=True)
model.load_state_dict(weight)
model.eval()

#%%

from flask import Flask, request
import threading
from PIL import ImageGrab
import numpy as np
import time
import pyautogui
import pygetwindow as gw
import ctypes
import math

import  aimbot

SENSI=3

MOUSE_DIRECTIONS = [
    (0, 0),     # 0 = pas de mouvement
    (-200, 0),   # 1 = gauche
    (200, 0),    # 2 = droite
    #(0, -50),   # 3 = haut
    #(0, 50),    # 4 = bas
    #(-30, -30), # 5 = diag gauche haut
    #(30, -30),  # 6 = diag droite haut
    #(-30, 30), # 5 = diag gauche bas
    #(30, 30),  # 6 = diag droite bas
]

PUL = ctypes.POINTER(ctypes.c_ulong)
INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001

class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", PUL)
    ]

class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("mi", MOUSEINPUT)
    ]

SendInput = ctypes.windll.user32.SendInput

def send_mouse_move(dx, dy):
    mi = MOUSEINPUT(dx, dy, 0, MOUSEEVENTF_MOVE, 0, None)
    inp = INPUT(INPUT_MOUSE, mi)
    SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))


def move_mouse(dx,dy):
    #pt = POINT()
    #GetCursorPos(ctypes.byref(pt))


    send_mouse_move(dx, dy)
    
    
def is_cs2_focused():
    win = gw.getActiveWindow()
    return win and "Counter-Strike" in win.title


class Player:
    def __init__(self):
        self.premove="q"
        self.model=model

    def apply_action(self, action):
        move, mouse = action
        dx, dy = MOUSE_DIRECTIONS[mouse]
        pyautogui.keyUp(self.premove)
        if move == 0:  # gauche
            self.premove="a"
    
    
        elif move == 1:  # droite
            self.premove="d"
    
    
    
        elif move == 2:  # avancer
            self.premove="w"
    
    
    
        elif move == 3:  # reculer
            self.premove="s"
            
    
        elif move == 4:  # saut
            self.premove="space"
            
        pyautogui.keyDown(self.premove)
        move_mouse(int(SENSI*dx), int(SENSI*dy))
    def _get_image(self):
        img = ImageGrab.grab()
        img = img.resize((W, H))
        img = np.array(img)        # [H, W, 3], uint8
        img = img.astype(np.float32) / 255.0   # normalisation
        #self.img=img
        img = np.transpose(img, (2, 0, 1))     # CHW
        
        return torch.tensor(img).unsqueeze(0)  # [1, 3, H, W]
    
    def pred(self):
        obs = self._get_image().to(device)
    
        with torch.no_grad():
            pred_move, pred_vis = self.model(obs)
    
        # argmax sur la bonne dimension
        move = int(pred_move.argmax(dim=1).item())
        vision = int(pred_vis.argmax(dim=1).item())
    
        action = (move, vision)
        self.apply_action(action)
    
    def play(self):
        if not is_cs2_focused():
            return
        if aimbot.target_detected:
            pyautogui.keyUp(self.premove)
            time.sleep(0.05)
            return 
        self.pred()
    

app = Flask(__name__)






if __name__ == "__main__":
    # Lancer Flask (GSI)
    threading.Thread(target=aimbot.capture_loop, daemon=True).start()

    player=Player()

    while True:
        player.play()
        time.sleep(0.05)
