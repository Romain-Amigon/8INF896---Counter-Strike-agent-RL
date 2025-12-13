# test_dm.py
# author : Cédric GAUTHERET

import torch
from torch.utils.data import DataLoader, random_split
from dm_dataset import DeathmatchDataset
from dm_model import DMTransformer
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["Forward/Idle", "Left", "Backward", "Right"]

# chargement des données de test
full_ds = DeathmatchDataset("behaviorTreeTeamFeatureStore_28.hdf5", player="CT 0")
train_size = int(0.9 * len(full_ds))
val_size = len(full_ds) - train_size

# IMPORTANT: On utilise la même seed que le train pour avoir les mêmes données de test
_, test_ds = random_split(full_ds, [train_size, val_size], generator=torch.Generator().manual_seed(42))
test_dl = DataLoader(test_ds, batch_size=512, shuffle=False)

# charger le modèle entrainé
model = DMTransformer().to(DEVICE)
model.load_state_dict(torch.load("dm_model.pt", map_location=DEVICE))
model.eval()

# prédictions
all_preds = []
all_labels = []

print("Démarrage du test...")
with torch.no_grad():
    for batch in test_dl:
        x = batch["tokens"].to(DEVICE)
        y = batch["target"].to(DEVICE)

        outputs = model(x)
        _, predicted = torch.max(outputs, 1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

# matrice de Confusion
cm = confusion_matrix(all_labels, all_preds)
print("Matrice de confusion brute :")
print(cm)

# affichage graphique
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
disp.plot(cmap=plt.cm.Blues)
plt.title("Matrice de Confusion (Données de Test)")
plt.savefig("confusion_matrix.png")
print("Matrice sauvegardée dans confusion_matrix.png")
plt.show()