from flask import Flask, request
import threading
from gymnasium import Env, spaces
from PIL import ImageGrab
import numpy as np
import time
import pyautogui
from stable_baselines3 import PPO
import pygetwindow as gw
import ctypes
import math

import  aimbot
from stable_baselines3 import PPO # Or other algorithms like A2C, SAC, etc.
from stable_baselines3.ppo import MultiInputPolicy
import pygame
pygame.init()
WINDOW_WIDTH, WINDOW_HEIGHT = 400, 300
screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
pygame.display.set_caption("CS2 Bot - Entraînement")
rewards_history = []

def draw_rewards_curve(screen, rewards):
    screen.fill((30, 30, 30))  # fond gris foncé

    if len(rewards) < 2:
        pygame.display.flip()
        return

    # Normaliser les rewards dans la hauteur de l’écran
    max_reward = max(rewards[-200:]) if rewards else 1
    min_reward = min(rewards[-200:]) if rewards else -1
    range_reward = max_reward - min_reward if max_reward != min_reward else 1

    # On prend les 200 derniers points pour éviter le lag
    points = []
    for i, r in enumerate(rewards[-200:]):
        x = int(WINDOW_WIDTH * (i / 200))
        y = int(WINDOW_HEIGHT - ((r - min_reward) / range_reward) * WINDOW_HEIGHT)
        points.append((x, y))

    # Tracer la courbe
    pygame.draw.lines(screen, (0, 255, 0), False, points, 2)

    # Ajouter texte infos
    font = pygame.font.SysFont(None, 24)
    text = font.render(f"Reward: {rewards[-1]:.2f}", True, (255, 255, 255))
    screen.blit(text, (10, 10))

    pygame.display.flip()

START=time.time()

start =False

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

pyautogui.FAILSAFE = False

WIDTH,HEIGHT = pyautogui.size()[0]//4,pyautogui.size()[1]//4

app = Flask(__name__)

shared_data = {"health": 101, "kills": -1}

def stop_all_keys():
    for key in ['w', 'a', 's', 'd']:
        pyautogui.keyUp(key)

@app.route('/', methods=['POST'])
def on_gsi():
    try:
        
        data = request.get_json()
        #print(data)
        shared_data["health"] = data['player']['state']['health']
        shared_data["kills"] = data['player']['state']['round_kills']
    except:
        pass
    return {}

class GameEnv(Env):
    def __init__(self):
        super(GameEnv, self).__init__()

        self.prev_health = 100
        self.prev_kills = 0
        self.history_len = 20   
        num_mouse_directions = len(MOUSE_DIRECTIONS)
        image_space = spaces.Box(
            low=0, high=255, shape=(HEIGHT,WIDTH, 3), dtype=np.uint8
        )
        history_space = spaces.Box(
            low=0, high=max(5, num_mouse_directions - 1), 
            shape=(self.history_len * 2,), dtype=np.float32 
            # Using float32 for consistency with PPO
        )
        self.observation_space = spaces.Dict({
            "image": image_space,
            "action_history": history_space,
        })
        self.action_space = spaces.MultiDiscrete([5, len(MOUSE_DIRECTIONS)])

        self.time_since_last_kill=0

        self.last_obs=np.array([[[0,0,0] for i in range(WIDTH)] for _ in range(HEIGHT)])
        self.START=START
        self.premove="q"
        self.time_blocked=0
        self.time_same_move=0
        self.pre_vision=0
        self.time_same_vis=0
        self.last_move=[-1 for i in range(self.history_len)]
        self.last_vision=[-1 for i in range(self.history_len)]

    def _get_image(self):
        image = ImageGrab.grab()
        image = image.resize((WIDTH,HEIGHT))
        return np.array(image)

    def _get_action_history_obs(self):
        """Concatenates move and mouse history into a flat numpy array."""
        # Concatenate the two lists and convert to a numpy array of floats
        history =self.last_move + self.last_vision
        return np.array(history, dtype=np.float32)
    
    def _get_obs(self):
        """Returns the full observation dictionary."""
        image_obs = self._get_image()
        history_obs = self._get_action_history_obs()
        
        return {
            "image": image_obs,
            "action_history": history_obs,
        }

    def reset(self, seed=None, options=None):
        self.prev_health = shared_data["health"]
        self.prev_kills = shared_data["kills"]
        obs = self._get_obs()
        return self._get_obs(), {}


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
        
        for i in range(len(self.last_move)-1):
            self.last_move[i]=self.last_move[i+1]
        self.last_move[-1]=move

        for i in range(len(self.last_vision)-1):
            self.last_vision[i]=self.last_vision[i+1]
        self.last_vision[-1]=mouse       
        move_mouse(int(SENSI*dx), int(SENSI*dy))


    def step(self, action):
        #print(action)
        truncated = False
        obs = self._get_obs() # NEW structured observation
        if time.time()-self.START>57*60:
            pyautogui.press("C")
            time.sleep(0.1)
            pyautogui.write('mp_restartgame 1')
            time.sleep(0.1)
            pyautogui.press("enter")
            time.sleep(0.1)
            pyautogui.press("esc")
            self.START=time.time()
            truncated = True
            

        if not is_cs2_focused():
            return obs, -1, False, False, {"warning": "CS2 not focused"}
        #print( aimbot.target_detected)
        if aimbot.target_detected:
            stop_all_keys()
            reward = 0
            obs = self._get_obs()
            draw_rewards_curve(screen, rewards_history) 
            time.sleep(0.05)
            return obs, reward, False, False, {"blocked": True}
    
    
    
        move, mouse = action
        if move==self.premove:
            self.time_same_move+=1
        else:
            self.time_same_move=0 
        
        if mouse== self.pre_vision:
            self.time_same_vis+=1
        else:
            self.time_same_vis=0 
            self.pre_vision=mouse
        # Appliquer l’action seulement si aucun ennemi n’est détecté
        self.apply_action(action)
    
        # Juste après l’action, on vérifie à nouveau
        if aimbot.target_detected:
            stop_all_keys()
            reward = 0
            obs = self._get_obs()
            draw_rewards_curve(screen, rewards_history)
            time.sleep(0.05)
            return obs, reward, False, False, {"blocked": True}
    

        time.sleep(0.01)
    
        
        image_obs = obs["image"]
        
        hist_move = self.last_move
        hist_vision = self.last_vision
    
        
        reward = 0
        
        if hist_move.count(move)>12:
            reward-=hist_move.count(move)*1.5
        if hist_vision.count(mouse)>10:
            reward-= hist_vision.count(mouse)*1.5

        # Reward GSI
        
        self.time_since_last_kill+=1
        
        if shared_data["kills"] > self.prev_kills : 
            
            self.time_since_last_kill=0
        reward += (shared_data["kills"] - self.prev_kills) *100
        #reward -= max(0, self.prev_health - shared_data["health"]) * 0.5
        

        # Anti blocage
        diff = np.mean(np.abs(image_obs.astype(np.float32) - self.last_obs.astype(np.float32)))

        if diff<2.2 : 
            self.time_blocked+=1
            reward -=self.time_blocked*2
        else :
            self.time_blocked=0
    
        # Mémorisation états
        self.prev_health = shared_data["health"]
        self.prev_kills = shared_data["kills"]
        self.last_obs = image_obs
        
        if aimbot.target_detected:

            reward += 2.0  # stable = bon

        else:
            # Quand aucune cible n'est détectée, récompense l’exploration visuelle
            reward += math.log(1 + diff)

            
        terminated = False
        
        
        rewards_history.append(reward)
        
        draw_rewards_curve(screen, rewards_history)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()

        return obs, reward, terminated, truncated, {}


def run_flask():
    app.run(host="0.0.0.0", port=3000)

if __name__ == "__main__":
    threading.Thread(target=run_flask, daemon=True).start()
    capture_thread = threading.Thread(target= aimbot.capture_loop, daemon=True)
    capture_thread.start()

    while shared_data["health"] == 101 and shared_data["kills"] == -1 and not start:
        print("En attente GSI...")
        time.sleep(1)
    
        
    start=True
    env = GameEnv()
    #model = PPO(MultiInputPolicy, env, verbose=1, n_steps=256, batch_size=64,ent_coef=0.1)
    model = PPO.load("cs2_agentbien", env=env)
    try:
        model.learn(total_timesteps=250000)
        model.save("cs2_agent")
    except KeyboardInterrupt:
        print("Arrêt")
