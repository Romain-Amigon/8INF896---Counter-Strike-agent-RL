# train_dm.py

import torch
from torch.utils.data import DataLoader
from dm_dataset import DeathmatchDataset
from dm_model import DMTransformer
import torch.nn.functional as F

ds = DeathmatchDataset("behaviorTreeTeamFeatureStore_28.hdf5", player="CT 0")
dl = DataLoader(ds, batch_size=512, shuffle=True)

model = DMTransformer()
opt = torch.optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(200):
    total = 0
    for batch in dl:
        x = batch["tokens"]
        y = batch["target"]

        pred = model(x)
        loss = F.cross_entropy(pred, y)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total += loss.item()

    print(f"Epoch {epoch}: loss={total/len(dl)}")

torch.save(model.state_dict(), "dm_model.pt")