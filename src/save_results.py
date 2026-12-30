import os
import shutil

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from CNN_model import ECGNet
from GNN_model import ECGGraphNet, join

LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
RUN = "part0_seed42"                       # the name of this experiment
BATCH = 32
device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("results/tables", exist_ok=True)

# ---------- 1. keep a copy of both models that the next training will not overwrite ----------
for name in ["cnn", "gnn"]:
    shutil.copy(f"models/{name}_part0.pt", f"models/{name}_{RUN}.pt")
    print("Copied", f"models/{name}_part0.pt", "->", f"models/{name}_{RUN}.pt")

# ---------- 2. the validation recordings ----------
signals = np.load("data/processed/part0_signals.npy", mmap_mode="r")
answers = np.load("data/processed/part0_labels.npy")
split = np.load("data/processed/part0_split.npy")
exams = pd.read_csv("data/raw/exams.csv").set_index("exam_id")
graphs = torch.load("data/processed/part0_graphs.pt")
skipped = pd.read_csv("data/processed/part0_skipped.csv")

val_rows = np.where(split == "validation")[0]
val_graphs = [g for g in graphs if g["split"] == "validation"]
exam_of_row = {g["row"]: g["exam_id"] for g in graphs}            # row -> exam id
exam_of_row.update(dict(zip(skipped["row"], skipped["exam_id"])))  # also the skipped ones

# ---------- 3. CNN scores: every validation recording ----------
cnn = ECGNet().to(device)
cnn.load_state_dict(torch.load(f"models/cnn_{RUN}.pt", map_location=device))
cnn.eval()
cnn_scores = []
with torch.no_grad():
    for start in range(0, len(val_rows), BATCH):
        x = torch.from_numpy(np.array(signals[val_rows[start:start + BATCH]], dtype="float32"))
        cnn_scores.append(torch.sigmoid(cnn(x.to(device))).cpu().numpy())
cnn_scores = np.concatenate(cnn_scores)

# ---------- 4. GNN scores: the validation recordings that have a graph ----------
gnn = ECGGraphNet().to(device)
gnn.load_state_dict(torch.load(f"models/gnn_{RUN}.pt", map_location=device))
gnn.eval()
gnn_scores = {}
with torch.no_grad():
    for start in range(0, len(val_graphs), BATCH):
        batch = val_graphs[start:start + BATCH]
        scores = torch.sigmoid(gnn(*join(batch, device))).cpu().numpy()
        for g, s in zip(batch, scores):
            gnn_scores[g["row"]] = s

# ---------- 5. one table, one line per recording ----------
table = pd.DataFrame({"row": val_rows, "exam_id": [exam_of_row[r] for r in val_rows]})
table["patient_id"] = exams.loc[table["exam_id"], "patient_id"].to_numpy()
table["has_graph"] = [r in gnn_scores for r in val_rows]
for i, name in enumerate(LABELS):
    table[name + "_true"] = answers[val_rows, i].astype(int)
    table[name + "_cnn"] = cnn_scores[:, i]
    table[name + "_gnn"] = [float(gnn_scores[r][i]) if r in gnn_scores else np.nan
                            for r in val_rows]
# full scores are kept: rounding them creates ties, and ties change the PR-AUC a little
table.to_csv(f"results/tables/val_predictions_{RUN}.csv", index=False, float_format="%.6f")

# ---------- 6. PR-AUC, on the recordings that both models saw ----------
both = table[table["has_graph"]]
summary = pd.DataFrame({
    "problem": LABELS,
    "sick_cases": [int(both[n + "_true"].sum()) for n in LABELS],
    "random_guess": [round(both[n + "_true"].mean(), 3) for n in LABELS],
    "CNN": [round(average_precision_score(both[n + "_true"], both[n + "_cnn"]), 3) for n in LABELS],
    "GNN": [round(average_precision_score(both[n + "_true"], both[n + "_gnn"]), 3) for n in LABELS],
})
mean = pd.DataFrame({"problem": ["MEAN"], "CNN": [round(summary["CNN"].mean(), 3)],
                     "GNN": [round(summary["GNN"].mean(), 3)]})
summary = pd.concat([summary, mean], ignore_index=True)
summary["sick_cases"] = summary["sick_cases"].astype("Int64")       # whole numbers, empty for MEAN
summary.to_csv(f"results/tables/val_pr_auc_{RUN}.csv", index=False)

print("\nValidation recordings:", len(table), "| with a graph:", len(both))
print(summary.to_string(index=False))
print("\nSaved results/tables/val_predictions_" + RUN + ".csv")
print("Saved results/tables/val_pr_auc_" + RUN + ".csv")