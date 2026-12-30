import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from CNN_model import ECGNet               

LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
EPOCHS = 20                                # how many times we go through the training data
BATCH = 32                                 # how many ECGs at once
torch.manual_seed(42)
np.random.seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- 1. load the prepared data ----------
signals = np.load("data/processed/part0_signals.npy")      # float16, stays in memory
answers = np.load("data/processed/part0_labels.npy")
split = np.load("data/processed/part0_split.npy")
train_rows = np.where(split == "train")[0]
val_rows = np.where(split == "validation")[0]
# the test recordings are NOT loaded into any step: we keep them for the end
print("train:", len(train_rows), "| validation:", len(val_rows), "| device:", device)

# ---------- 2. model, mistake measure, and optimiser ----------
model = ECGNet().to(device)
loss_function = nn.BCEWithLogitsLoss()     # measures how wrong the 6 yes/no answers are
optimiser = torch.optim.Adam(model.parameters(), lr=0.001)   # changes the numbers to be less wrong


def get_batch(rows):
    x = torch.from_numpy(signals[rows].astype("float32")).to(device)
    y = torch.from_numpy(answers[rows]).to(device)
    return x, y


def validate():
    """Score the validation recordings without learning from them."""
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(val_rows), BATCH):
            x, _ = get_batch(val_rows[start:start + BATCH])
            scores.append(torch.sigmoid(model(x)).cpu().numpy())
    scores = np.concatenate(scores)
    return [average_precision_score(answers[val_rows, i], scores[:, i]) for i in range(6)]


# ---------- 3. training ----------
best = 0
for epoch in range(1, EPOCHS + 1):
    begin = time.time()
    model.train()
    order = np.random.permutation(train_rows)              # new order every time
    total = 0
    for start in range(0, len(order), BATCH):
        x, y = get_batch(order[start:start + BATCH])
        optimiser.zero_grad()              # forget the previous step
        loss = loss_function(model(x), y)  # 1) guess and measure the mistake
        loss.backward()                    # 2) find which numbers caused it
        optimiser.step()                   # 3) correct them a little
        total += loss.item() * len(x)

    per_label = validate()
    mean_score = np.mean(per_label)
    note = ""
    if mean_score > best:                  # keep the best version of the model
        best = mean_score
        torch.save(model.state_dict(), "models/cnn_part0.pt")
        note = "  <- best, saved"
    print(f"epoch {epoch:2d} | train loss {total / len(order):.4f} | "
          f"validation PR-AUC {mean_score:.3f} | {time.time() - begin:.0f} s{note}")

# ---------- 4. the best model, problem by problem ----------
model.load_state_dict(torch.load("models/cnn_part0.pt"))
print("\nValidation PR-AUC of the best model:")
print("problem   PR-AUC   random guess would get")
for name, score, rate in zip(LABELS, validate(), answers[val_rows].mean(axis=0)):
    print(f"{name:8s}  {score:.3f}    {rate:.3f}")