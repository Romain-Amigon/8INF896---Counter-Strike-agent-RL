# 8INF896


## Séminaire thématique sur l'intelligence artificielle (projet)

Auteurs : Cédric GAUTHERET et Romain AMIGON


## Introduction

Pour rappel notre projet consiste à créer un bot capable de jouer au jeu Counter-Strike 2, ua mode deathmatch
(donc chacun pour soi), sur la map Dust2, de façon autonome.

Après discussion avec l'ensignant nous avons décidé de partir sur une approche d'apprentissage par renforcement
afin d'explorer et de découvrir cette méthode que nous avons assez peu utilisé dans notre scolarité,
même en sachant d'avance que ça ne marcherait pas dû à la complexité de l'environnement. 

De plus, complexité supplémentaire, loe bot doit être rapide, en "temps-réel".


Nous avons décidé de séparer le bot en deux parties :

    - aim-bot
    
    - move-bot

## Aim-bot

Un aim bot est un bot capable de viser et tirer automatiquement sur les ennemis.

après quelques tests peu concluant d'un CNN entièrements créé par nous-même, nous avons décidé d'utiliser YOLO,
Nous avons trouvé le dataset suivant https://www.kaggle.com/datasets/merfarukgnaydn/counter-strike-2-body-and-head-classification ,
Le projet github contient un fichier des poids déjà entrainé, on s'est dit que refaire un entrainement de notre
côté donnerait les mêmes résultats, voir moins bon à cause du matériel, nous avons décidé de prendre les poids
déjà entrainés.

Le modèle renvoie 4 classes: corps d'un antiterroriste (CT), tête d'un CT, corps d'un terroriste(T), tête d'un terroriste

Nous sommes en free for all, nous ne faisons donc pas la différence entre AT et T.

L'aimbot donne des bons résultats et est rapide.
(exemple de vidéos : https://drive.google.com/drive/folders/1t1Aud5iPvyGSSFF8HmYalYegcLfbo77a )

( Nous notons surtout qu'il est très efficace pour rectifier une visée humaine, mais ce n'est pas le but du projet)

## Move-Bot

Le mouvement dans un jeu comme CS est compliqué :

il doit s'adapter à la situation, nous ne bougeons pas pareil en fonction de la présence d'un ennemi ou notons
Sur des grandes lignes droites il faut rester l'angle de vision le plus fixe possible mais dans des endroits 
avec beaucoups de croisements, ou bloquer contre un mur il faut changer très rapidement l'angle de vision

Ce sont que nous pouvons faire en tant qu'humain mais qu'un bot doit apprendre dans un environnement qui est grand,
similaire, continu et changeant.

### Reinforcement Learning

Nous avons fait les choix suivants :
    - mouvement : limité à avancer, reculer, droite, gauche, sauter
                Pas besoin de recharger le jeu fait tout seul, nous avons exclu la possibilité de s'accroupir et marcher lentement
                une seule action peut être faite à la fois
    
    - angle de vision : au départ nous avons donné la possibilité de change l'angle de vision dans 8 directions différentes
        mais nous avons remarqué que le possibilté de regarder vers le haut ou le bas entraine de nombreux problèmes et peu utile^
        pour le mouvement, nous avons donc restraint la vision a 3 possibilité : ne rien faire, gauche droite   
        (l'aim bot s'oocupe de viser vers le haut / bas)

    - utiliser la bibliothèque python gymnasium, reconnu en RL

    - Utiliser que l'image actuelle en input, l'API de CS ne donne aucune informations utiles au joueur (il faudrait utiliser  
        un OCR ou un setup à double compte mais trop couteux en temps)


Nous avons entrainé plusieurs modèles pour tester :



Modèle 1 (simple)
- kill : gros bonus  
- mort : gros malus  
- perte de PV : malus  
- bloquer dans un mur\* : malus  

Modèle 2
- kill : gros bonus  
- bloquer dans un mur\* : malus  
- ajout d'un compteur depuis le dernier kill : `malus = time_since_last_kill / 10`  
- cible détectée : bonus  

Modèle 3
- kill : gros bonus  
- bloquer dans un mur\* : malus  
- ajout d'un compteur depuis le dernier kill : `malus = time_since_last_kill / 10`  
- ajout d'un compteur pour le nombre de frames bloqué contre un mur : `malus = 2 ** time_since_bloqued`  
- cible détectée : bonus  
- frame variée : bonus  

Modèle 4
- kill : gros bonus  
- bloquer dans un mur\* : malus  
- ajout d'un compteur depuis le dernier kill : `malus = time_since_last_kill / 10`  
- ajout d'un compteur pour le nombre de frames bloqué contre un mur : `malus = 2 ** time_since_bloqued`  
- ajout d'un compteur pour le nombre de frames avec la même action de mouvement : `malus = 1.8 ** time_same_move`  
- ajout d'un compteur pour le nombre de frames avec la même action de vision : `malus = 1.3 ** time_same_vis`  
- cible détectée : bonus  
- frame variée : bonus  
- aléatoire (entropie) × 10  

Modèle 5
> Modification de l'entrée : image + liste des 20 dernières actions de mouvement et de visée.

- kill : gros bonus  
- bloquer dans un mur\* : malus  
- ajout d'un compteur depuis le dernier kill : `malus = time_since_last_kill / 10`  
- ajout d'un compteur pour les frames bloqué contre un mur : `malus = 2 ** time_since_bloqued`  
- si l'action de mouvement apparaît plus de 10 fois dans l'historique :  
  `malus = 2 ** ( hist_move.count(move)-5)`  
- si l'action de vision apparaît plus de 10 fois dans l'historique :  
  `malus = 2 ** ( hist_vision.count(mouse)-5)`  
- cible détectée : bonus  
- frame variée : bonus  

Modèle 5.5
> Modification de la décision de test : maintenant décision stochastique et non déterministe.

- kill : gros bonus  
- bloquer dans un mur\* : malus  
- ajout d'un compteur depuis le dernier kill : `malus = time_since_last_kill / 10`  
- ajout d'un compteur pour les frames bloqué contre un mur : `malus = 2 ** time_since_bloqued`  
- si l'action de mouvement apparaît plus de 13 fois dans l'historique :  
  `malus = hist_move.count(move)*1.5`  
- si l'action de vision apparaît plus de 10 fois dans l'historique :  
  `malus = hist_vision.count(mouse)*1.5`  
- cible détectée : bonus  
- frame variée : bonus  


D'autres scoring ont été essayé mais ils donnaient des résultats similaires aux 5 modèles présentés.

\* Pour savoir si le bot etait bloqué on gardait en mémoire la frame précédente et on faisait la moyenne des différences
absolues entre celle ci et la frame actuelle

Résultats :
| Modèle | Résultat / Observation |
| :--- | :--- |
| **Modèle 1** | Reste bloqué dans les murs. |
| **Modèle 2** | Reste bloqué dans les murs. |
| **Modèle 3** | Fait toujours les mêmes actions, mais avec la visée opposée au mouvement. Cela crée des mouvements en spirale permanents, évitant le blocage et maximisant le bonus de "frame variée", mais le bot tourne en rond. |
| **Modèle 4** | Principalement des spirales, avec une action différente environ 1 fois sur 100. |
| **Modèle 5** | ne fait que sauter, regard fixe |
| **Modèle 5.5** | bouge beaucoup de façon presque équiprobable !!  |

Au final, nous avons remarqué que les meilleurs résultats (plus de kill) étaient obtenu au début de l'entrainement
avec un modele semi-aléatoire ou avec une décisions stochastique, c'est-à-dire que nous ne prenons pas l'action avec la plus grande probabilité, on laisse le droit à toutes les actions, tirées aléatoirements selon leurs probabilités,
le but est donc de générer une loi aléatoire centrée en la meilleure action en fonction de l'observation.
Le fait que le modèle 5.5 fait de nombreuses actions différentes pour des observations semblables montrent ques les actions sont presques équiprobables

Idées d'améliorations :

Déjà la map est similaire en tout ses points (mêmes couleurs, mêmes batiments et murs, ...) il est difficile pour l'IA de savoir ou elle se trouve
et de différencier les endroits, une possibilité pour résoudre ce produit est d'utiliser une carte 3D (préfaite ou faite en temps réels comme Depth Anything).

Commencer avec des poids déjà préfaits obtenu avec du  Behavioural Cloning (voir partie suivante)

enregistrer les images,des features ou un hash, afin de savoir si on a déjà visité cet endroit et imposer un malus si c'est le cas.
![alt text]({526C8671-7C05-40D4-8D06-186B27C733DE}.png)

### Cloning Behaviour

Nous avons aussi essayé une autre méthode, le cloning behaviour, c'est-à-dire qu'on entraine un modèle de réseau de neurones à partir d'un dataset obtenu
des actions d'un humain. Dans notre état de l'art nous avons trouvé cet article https://arxiv.org/pdf/2104.04258 ,en utilisant le dataset utilisé 
(uniquement partie sur Dust2)  nous avons pu entrainer des réseaux de neurones.

Modèle 1 : 
  réseaux classiques couches de convolution -> MLP ->sortie label des classes, pour tester
  Résultat: tourne en rond


Modèle 2 : 
  utilisation de LSTM, étant donné que le défi est de savoir quel mouvement faire en fonction de la position sur la map, utiliser des LSTM semble être une bonne idée pour utiliser la mémoire des cellules afin de se rappeler de la map, mais ça n'a pas marché
  Résultat : tourne en rond


-----

## Mouvement via Transformer

Cette partie du projet ``./transformer/`` tente d'implémenter un agent autonome pour Counter-Strike capable d'apprendre des mouvements de joueurs et de naviguer sur la carte **de\_dust2**.

L'implémentation s'inspire de l'article suivant : https://davidbdurst.com/mlmove/Learning%20to%20Move%20Like%20Professional%20Counter-Strike%20Players.pdf

Le système utilise l'apprentissage par imitation (**Behavior Cloning**) via un réseau de neurones **Transformer**. Il se compose d'un pipeline d'entraînement sur des données `.hdf5` et d'un script d'inférence en temps réel utilisant la vision par ordinateur (lecture de la minimap).

## Pré-requis python

Installez les dépendances nécessaires via `pip` :

```bash
pip install torch numpy opencv-python mss pyautogui h5py matplotlib scikit-learn
```

## Fichiers requis

En plus des fichiers présents sur le Git, il faut télécharger le jeu de données ici : https://davidbdurst.com/mlmove/#download-instructions

Et placer le fichier dans le même répertoire sous le nom : ``behaviorTreeTeamFeatureStore_28.hdf5``


## Structure du Projet

  * **`dm_model.py`** : Définit l'architecture du réseau de neurones (`DMTransformer`). C'est un encodeur Transformer léger prenant 5 features en entrée.
  * **`dm_dataset.py`** : Gère le chargement des données HDF5. Prépare les paires `(état_t, action_t)` pour l'entraînement.
  * **`dm_features.py`** : Extrait les features brutes du dataset (Position X/Y/Z, Santé, Accroupissement).
  * **`dm_actions.py`** : Convertit les changements de position entre deux ticks en actions discrètes (W, A, S, D).
  * **`train_dm.py`** : Script d'entraînement. Charge les données, entraîne le modèle et sauvegarde les poids dans `dm_model.pt`. Génère les courbes d'apprentissage.
  * **`test_dm.py`** : Script d'évaluation. Charge le modèle entraîné et génère une matrice de confusion sur le jeu de test.
  * **`dm_inference.py`** : **Script principal pour l'agent en jeu.** Capture l'écran, analyse la minimap pour localiser le joueur, et envoie les commandes clavier via `pyautogui`.


## Utilisation

### 1\. Entraînement du modèle

Lancez l'entraînement pour créer le fichier de poids `dm_model.pt`. Par défaut, le script s'entraîne sur 200 époques.

```bash
python train_dm.py
```

*Sortie : `dm_model.pt` et `training_curves.png`.*

### 2\. Évaluation

Vérifiez la performance du modèle sur des données non vues.

```bash
python test_dm.py
```

*Sortie : Affiche et sauvegarde la matrice de confusion (`confusion_matrix.png`).*

### 3\. Inférence (Lancement de l'agent)

Le programme est fonctionnel mais ne produit rien d'intéressant comme expiqué lors de la présentation

Une fois le modèle entraîné, lancez le jeu (CS:GO / CS2) sur **de\_dust2** en match à mort (le jeu doit être en 1920x1080).


```bash
python dm_inference.py
```

**Fonctionnement de l'inférence :**

1.  Capture de la zone de la minimap via `mss`.
2.  Détection de l'angle et de la position locale du joueur via OpenCV.
3.  Projection des coordonnées sur la carte globale (`de_dust2_radar.png`).
4.  Prédiction de la prochaine action par le modèle Transformer.
5.  Simulation de la touche (W, A, S, D).

### Mapping Map

Le script `dm_inference.py` utilise une transformation affine pour aligner la minimap rotative du jeu avec la carte statique globale.