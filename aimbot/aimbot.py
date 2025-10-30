# -*- coding: utf-8 -*-
"""
Created on Wed Oct 22 17:20:08 2025

@author: Romain
"""
import threading
import random as rd
from ultralytics import YOLO
import pyautogui
import time
from PIL import ImageGrab

import numpy as np
import ctypes, time, math, random

pyautogui.FAILSAFE=False

SENSI =2


SetCursorPos = ctypes.windll.user32.SetCursorPos
INTERVAL = 0.2
SIGMA=5
model = YOLO("yolov8_csgo_cs2_model.pt")

# Windows API
PUL = ctypes.POINTER(ctypes.c_ulong)
INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000

largeur, hauteur = pyautogui.size()
CX,CY=largeur//2, hauteur//2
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
GetCursorPos = ctypes.windll.user32.GetCursorPos
GetSystemMetrics = ctypes.windll.user32.GetSystemMetrics
SM_CXSCREEN = 0
SM_CYSCREEN = 1

class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

# Conversion pixels -> coordonnées absolues (0..65535)
def px_to_absolute(x_px, y_px):
    screen_w = GetSystemMetrics(SM_CXSCREEN)
    screen_h = GetSystemMetrics(SM_CYSCREEN)
    ax = int(round(x_px * 65535 / (screen_w - 1)))
    ay = int(round(y_px * 65535 / (screen_h - 1)))
    return ax, ay

def send_mouse_absolute(ax, ay):
    flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE
    mi = MOUSEINPUT(ax, ay, 0, flags, 0, None)
    inp = INPUT(INPUT_MOUSE, mi)
    SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

def move_mouse(x_target_px, y_target_px, steps=50,classe=1):
    pt = POINT()
    GetCursorPos(ctypes.byref(pt))
    x0, y0 = pt.x, pt.y

    for i in range(1, steps + 1):
        t = i / steps
        # interpolation linéaire
        xi = x0 + (x_target_px - x0) * t
        yi = y0 + (y_target_px - y0) * t
        #xi=1.7*xi
        if classe ==1 or classe ==3:
            xi=rd.gauss(xi, SIGMA)
            yi=rd.gauss(yi, SIGMA)
        ax, ay =px_to_absolute(xi, yi)#int( xi),int(yi) 
        send_mouse_absolute(ax, ay)


import ctypes

# Déclarations Windows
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
    """
    Déplace la souris de manière relative de (dx, dy) en utilisant SendInput.
    dx > 0 -> droite, dx < 0 -> gauche
    dy > 0 -> bas,    dy < 0 -> haut
    """
    mi = MOUSEINPUT(dx, dy, 0, MOUSEEVENTF_MOVE, 0, None)
    inp = INPUT(INPUT_MOUSE, mi)
    SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))


def move_mouse_fps(x_target_px, y_target_px,sensi=SENSI,classe=0):
    #pt = POINT()
    #GetCursorPos(ctypes.byref(pt))
    x0, y0 = CX,CY

    dx = int(sensi*(x_target_px - x0))
    dy = int(sensi*(y_target_px - y0))
    if classe== 1 or classe == 3 :dy=dy-rd.randint(0,50)
    # envoyer directement le delta relatif
    send_mouse_move(dx, dy)

target_detected = False
def capture_loop():
    global target_detected
    while True:
        img = ImageGrab.grab()

        results = model.predict(source=np.array(img), save=False, show=False, verbose=False)
        boxes=results[0].boxes
            
        if boxes:
            target_detected =True
            #print("Boxes detected:", len(boxes), "tqrget_detectd:", target_detected)
            data = boxes.data.cpu().numpy()  # conversion GPU → CPU, plus rapide à manipuler
            # data contient [x1, y1, x2, y2, conf, cls]

            # --- 1️⃣ Filtrer les classes prioritaires (2 et 4)
            priority_mask = np.isin(data[:, 5], [2, 4])
            priority_boxes = data[priority_mask]

            if len(priority_boxes) > 0:
                # --- 2️⃣ Prendre la boîte avec la plus grande confiance
                best_box = priority_boxes[np.argmax(priority_boxes[:, 4])]
            else:
                # --- 3️⃣ Sinon, prendre la boîte la plus confiante parmi toutes
                best_box = data[np.argmax(data[:, 4])]

            # --- 4️⃣ Extraire les coordonnées
            x1, y1, x2, y2, conf, classe = best_box
            X = int((x2 + x1) // 2)
            Y = int((y2 + y1) // 2)
            #print(f"Moving to: ({X}, {Y})")
            #pyautogui.moveTo(X, Y, duration=0.1)
            #SetCursorPos(X,Y)
            #move_mouse(X,Y,classe=classe)
            move_mouse_fps(X, Y,classe=classe)
            #pyautogui.click()
            pyautogui.mouseDown()  
            
            pyautogui.mouseUp()  
            #SetCursorPos(largeur//2,hauteur//2)
        else:
            target_detected = False
            #print("No objects detected.")
    
            
        time.sleep(INTERVAL)



if __name__ == "__main__":

    capture_thread = threading.Thread(target=capture_loop, daemon=True)
    capture_thread.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Arrêt du programme.")
