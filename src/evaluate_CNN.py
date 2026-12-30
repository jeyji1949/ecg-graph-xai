import numpy as np
import torch
from sklearn.metrics import precision_recall_curve

from CNN_model import ECGNet

LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. the validation recordings (test stays untouched)
signals = np.load("data/processed/part0_signals.npy")
answers = np.load("data/processed/part0_labels.npy")
rows = np.where(np.load("data/processed/part0_split.npy") == "validation")[0]

# 2. the trained model gives a score between 0 and 1 for every problem
model = ECGNet().to(device)
model.load_state_dict(torch.load("models/cnn_part0.pt", map_location=device))
model.eval()
scores = []
with torch.no_grad():
    for start in range(0, len(rows), 32):
        x = torch.from_numpy(signals[rows[start:start + 32]].astype("float32")).to(device)
        scores.append(torch.sigmoid(model(x)).cpu().numpy())
scores = np.concatenate(scores)
truth = answers[rows]


def report(name, y, score, bar):
    alarm = score >= bar
    found = int((alarm & (y == 1)).sum())        # real cases found
    false = int((alarm & (y == 0)).sum())        # false alarms
    missed = int((~alarm & (y == 1)).sum())      # real cases missed
    recall = found / max(found + missed, 1)
    precision = found / max(found + false, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    print(f"{name:6s} {bar:5.2f} {found:6d} {missed:7d} {false:7d}"
          f" {recall:8.2f} {precision:10.2f} {f1:6.2f}")


header = "label    bar  found  missed  false   recall  precision     F1"

print("A) The same bar, 0.50, for every problem\n" + header)
for i, name in enumerate(LABELS):
    report(name, truth[:, i], scores[:, i], 0.5)

print("\nB) The best bar for each problem (highest F1)\n" + header)
for i, name in enumerate(LABELS):
    precision, recall, bars = precision_recall_curve(truth[:, i], scores[:, i])
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    report(name, truth[:, i], scores[:, i], bars[np.argmax(f1[:-1])])