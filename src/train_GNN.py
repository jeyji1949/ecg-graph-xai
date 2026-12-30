import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from CNN_model import scale_age_sex        # the same rule as for the CNN
from GNN_model import ECGGraphNet, ECGGraphNetAgeSex, ECGGraphNetTypes, join, link_types

LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
EPOCHS = 20                                # same settings as the CNN
BATCH = 32
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42   # python src/train_gnn.py 1
MODE = sys.argv[2] if len(sys.argv) > 2 else "plain"
# python src/train_gnn.py 1           -> plain GNN
# python src/train_gnn.py 1 age_sex   -> GNN + age and sex
# python src/train_gnn.py 1 types     -> GNN that hears the 3 link types separately
NAME = {"plain": "gnn", "age_sex": "gnn_agesex", "types": "rgnn"}[MODE]
RUN = f"{NAME}_part0_seed{SEED}"           # every file of this run carries this name
torch.manual_seed(SEED)
np.random.seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- 1. load the graphs ----------
graphs = torch.load("data/processed/part0_graphs.pt")
train_graphs = [g for g in graphs if g["split"] == "train"]
val_graphs = [g for g in graphs if g["split"] == "validation"]
val_answers = torch.cat([g["y"] for g in val_graphs]).numpy()
print("run:", RUN, "| train:", len(train_graphs), "| validation:", len(val_graphs), "| device:", device)

# ---------- 2. model, mistake measure, and optimiser ----------
model = {"plain": ECGGraphNet, "age_sex": ECGGraphNetAgeSex, "types": ECGGraphNetTypes}[MODE]().to(device)
loss_function = nn.BCEWithLogitsLoss()
optimiser = torch.optim.Adam(model.parameters(), lr=0.001)


def scores_of(batch):
    """6 scores for a list of graphs."""
    x, links, owner = join(batch, device)
    if MODE == "plain":
        return model(x, links, owner)
    if MODE == "types":
        return model(x, links, owner, link_types(batch, device))
    a = scale_age_sex(torch.cat([g["age"] for g in batch]), torch.cat([g["male"] for g in batch]))
    return model(x, links, owner, a.to(device))


def predict(some_graphs):
    """Scores between 0 and 1, without learning anything."""
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(some_graphs), BATCH):
            scores.append(torch.sigmoid(scores_of(some_graphs[start:start + BATCH])).cpu().numpy())
    return np.concatenate(scores)


def pr_auc(scores):
    return [average_precision_score(val_answers[:, i], scores[:, i]) for i in range(6)]


# ---------- 3. training ----------
best = 0
history = []                               # one line per epoch, saved at the end
for epoch in range(1, EPOCHS + 1):
    begin = time.time()
    model.train()
    order = np.random.permutation(len(train_graphs))
    total = 0
    for start in range(0, len(order), BATCH):
        batch = [train_graphs[i] for i in order[start:start + BATCH]]
        y = torch.cat([g["y"] for g in batch]).to(device)
        optimiser.zero_grad()
        loss = loss_function(scores_of(batch), y)
        loss.backward()
        optimiser.step()
        total += loss.item() * len(batch)

    mean_score = np.mean(pr_auc(predict(val_graphs)))
    note = ""
    if mean_score > best:
        best = mean_score
        torch.save(model.state_dict(), f"models/{RUN}.pt")
        note = "  <- best, saved"
    history.append({"epoch": epoch, "train_loss": round(total / len(order), 5),
                    "val_pr_auc": round(mean_score, 4), "seconds": round(time.time() - begin)})
    print(f"epoch {epoch:2d} | train loss {total / len(order):.4f} | "
          f"validation PR-AUC {mean_score:.3f} | {time.time() - begin:.0f} s{note}")

# ---------- 4. the best model, problem by problem ----------
pd.DataFrame(history).to_csv(f"results/tables/history_{RUN}.csv", index=False)
model.load_state_dict(torch.load(f"models/{RUN}.pt"))
print("\nValidation PR-AUC of the best model:")
print("problem   PR-AUC   random guess would get")
for name, score, rate in zip(LABELS, pr_auc(predict(val_graphs)), val_answers.mean(axis=0)):
    print(f"{name:8s}  {score:.3f}    {rate:.3f}")
print("\nSaved", f"models/{RUN}.pt", "and", f"results/tables/history_{RUN}.csv")