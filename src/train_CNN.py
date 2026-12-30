import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from CNN_model import ECGNet, ECGNetAgeSex, scale_age_sex

LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
EPOCHS = 20                                # how many times we go through the training data
BATCH = 32                                 # how many ECGs at once
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42   # python src/train_cnn.py 1
WITH_AGE_SEX = len(sys.argv) > 2 and sys.argv[2] == "age_sex"   # python src/train_cnn.py 1 age_sex
NAME = "cnn_agesex" if WITH_AGE_SEX else "cnn"
RUN = f"{NAME}_part0_seed{SEED}"           # every file of this run carries this name
torch.manual_seed(SEED)
np.random.seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- 1. load the prepared data ----------
signals = np.load("data/processed/part0_signals.npy")      # float16, stays in memory
answers = np.load("data/processed/part0_labels.npy")
split = np.load("data/processed/part0_split.npy")
info = np.load("data/processed/part0_age_sex.npy")         # column 0 = age, column 1 = is_male
age_sex = scale_age_sex(torch.from_numpy(info[:, 0]), torch.from_numpy(info[:, 1]))
train_rows = np.where(split == "train")[0]
val_rows = np.where(split == "validation")[0]
# the test recordings are NOT loaded into any step: we keep them for the end
print("run:", RUN, "| train:", len(train_rows), "| validation:", len(val_rows), "| device:", device)

# ---------- 2. model, mistake measure, and optimiser ----------
model = (ECGNetAgeSex() if WITH_AGE_SEX else ECGNet()).to(device)
loss_function = nn.BCEWithLogitsLoss()     # measures how wrong the 6 yes/no answers are
optimiser = torch.optim.Adam(model.parameters(), lr=0.001)   # changes the numbers to be less wrong


def get_batch(rows):
    x = torch.from_numpy(signals[rows].astype("float32")).to(device)
    y = torch.from_numpy(answers[rows]).to(device)
    a = age_sex[rows].to(device)
    return x, y, a


def scores_of(x, a):
    """The ECG-only model ignores a (age and sex)."""
    return model(x, a) if WITH_AGE_SEX else model(x)


def validate():
    """Score the validation recordings without learning from them."""
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(val_rows), BATCH):
            x, _, a = get_batch(val_rows[start:start + BATCH])
            scores.append(torch.sigmoid(scores_of(x, a)).cpu().numpy())
    scores = np.concatenate(scores)
    return [average_precision_score(answers[val_rows, i], scores[:, i]) for i in range(6)]


# ---------- 3. training ----------
best = 0
history = []                               # one line per epoch, saved at the end
for epoch in range(1, EPOCHS + 1):
    begin = time.time()
    model.train()
    order = np.random.permutation(train_rows)              # new order every time
    total = 0
    for start in range(0, len(order), BATCH):
        x, y, a = get_batch(order[start:start + BATCH])
        optimiser.zero_grad()              # forget the previous step
        loss = loss_function(scores_of(x, a), y)  # 1) guess and measure the mistake
        loss.backward()                    # 2) find which numbers caused it
        optimiser.step()                   # 3) correct them a little
        total += loss.item() * len(x)

    per_label = validate()
    mean_score = np.mean(per_label)
    note = ""
    if mean_score > best:                  # keep the best version of the model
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
for name, score, rate in zip(LABELS, validate(), answers[val_rows].mean(axis=0)):
    print(f"{name:8s}  {score:.3f}    {rate:.3f}")

print("\nSaved", f"models/{RUN}.pt", "and", f"results/tables/history_{RUN}.csv")