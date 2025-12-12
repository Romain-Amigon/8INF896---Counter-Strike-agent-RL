# train_dm.py

import torch
from torch.utils.data import DataLoader, random_split
from dm_dataset import DeathmatchDataset
from dm_model import DMTransformer
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

# Configuration
BATCH_SIZE = 512
LR = 1e-4
EPOCHS = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Chargement et Split des données
full_ds = DeathmatchDataset("behaviorTreeTeamFeatureStore_28.hdf5", player="CT 0")

# 80% Train, 20% Validation
train_size = int(0.8 * len(full_ds))
val_size = len(full_ds) - train_size
train_ds, val_ds = random_split(full_ds, [train_size, val_size], generator=torch.Generator().manual_seed(42))

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

print(f"Data split: {len(train_ds)} train, {len(val_ds)} validation")

print(f"Using device: {DEVICE}")

# 2. Modèle
model = DMTransformer().to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=LR)

# Listes pour les graphiques
history = {
    "train_loss": [], "train_acc": [],
    "val_loss": [], "val_acc": []
}

# 3. Boucle d'entrainement
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    correct = 0
    total_samples = 0

    for batch in train_dl:
        x = batch["tokens"].to(DEVICE)
        y = batch["target"].to(DEVICE)

        opt.zero_grad()
        pred = model(x)
        loss = F.cross_entropy(pred, y)
        loss.backward()
        opt.step()

        total_loss += loss.item()
        
        # Calcul accuracy train
        _, predicted = torch.max(pred, 1)
        correct += (predicted == y).sum().item()
        total_samples += y.size(0)

    avg_train_loss = total_loss / len(train_dl)
    avg_train_acc = correct / total_samples

    # 4. Validation
    model.eval()
    val_loss = 0
    val_correct = 0
    val_samples = 0
    
    with torch.no_grad():
        for batch in val_dl:
            x = batch["tokens"].to(DEVICE)
            y = batch["target"].to(DEVICE)
            
            pred = model(x)
            loss = F.cross_entropy(pred, y)
            val_loss += loss.item()
            
            _, predicted = torch.max(pred, 1)
            val_correct += (predicted == y).sum().item()
            val_samples += y.size(0)

    avg_val_loss = val_loss / len(val_dl)
    avg_val_acc = val_correct / val_samples

    # Stockage
    history["train_loss"].append(avg_train_loss)
    history["train_acc"].append(avg_train_acc)
    history["val_loss"].append(avg_val_loss)
    history["val_acc"].append(avg_val_acc)

    print(f"Epoch {epoch+1}/{EPOCHS} | "
          f"Train Loss: {avg_train_loss:.4f} Acc: {avg_train_acc:.4f} | "
          f"Val Loss: {avg_val_loss:.4f} Acc: {avg_val_acc:.4f}")

# Sauvegarde
torch.save(model.state_dict(), "dm_model.pt")
print("Modèle sauvegardé dans dm_model.pt")

# 5. Tracer les courbes
plt.figure(figsize=(12, 5))

# Courbe de Loss
plt.subplot(1, 2, 1)
plt.plot(history["train_loss"], label="Train Loss")
plt.plot(history["val_loss"], label="Val Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Courbe de Loss")
plt.legend()

# Courbe d'Accuracy
plt.subplot(1, 2, 2)
plt.plot(history["train_acc"], label="Train Acc")
plt.plot(history["val_acc"], label="Val Acc")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Courbe d'Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig("training_curves.png")
print("Graphiques sauvegardés dans training_curves.png")
plt.show()