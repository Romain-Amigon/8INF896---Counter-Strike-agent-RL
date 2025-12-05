# -*- coding: utf-8 -*-
"""
Created on Tue Nov  4 12:42:55 2025

@author: ramigon
"""

from stable_baselines3 import PPO
import time
import threading
from bot import GameEnv, app, aimbot, run_flask  # adapte le nom

if __name__ == "__main__":
    # Lancer Flask (GSI)
    threading.Thread(target=run_flask, daemon=True).start()
    threading.Thread(target=aimbot.capture_loop, daemon=True).start()

    env = GameEnv()

    print("Chargement du modèle entraîné...")
    model = PPO.load("cs2_agent", env=env)

    print("Lancement du test...")
    obs, _ = env.reset()

    while True:
        # Prédire la meilleure action
        action, _ = model.predict(obs, deterministic=True)

        # Appliquer l’action
        obs, reward, done, truncated, info = env.step(action)

        # Optionnel : afficher la récompense dans le terminal
        print(f"Reward: {reward:.2f}", end="\r")

        # Relancer si le joueur est mort
        if done:
            print("Le joueur est mort. Réinitialisation.")
            obs, _ = env.reset()
