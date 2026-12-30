import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from CNN_model import ECGNet, ECGNetAgeSex, scale_age_sex
from GNN_model import ECGGraphNet, ECGGraphNetAgeSex, ECGGraphNetTypes, join, link_types

LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
SEEDS = [42, 1, 2]
REPEATS = 1000                             # how many times we re-draw the patients
BATCH = 32
device = "cuda" if torch.cuda.is_available() else "cpu"

# which two models to compare:
#   python src/compare_seeds.py                     -> cnn vs gnn
#   python src/compare_seeds.py cnn cnn_agesex      -> does age + sex help the CNN?
#   python src/compare_seeds.py gnn gnn_agesex      -> does age + sex help the GNN?
#   python src/compare_seeds.py gnn rgnn            -> does hearing the link types help?
A, B = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("cnn", "gnn")
NAME_A, NAME_B = A.upper(), B.upper()

# ---------- 1. check that every model exists ----------
missing = [f"models/{m}_part0_seed{s}.pt" for m in [A, B] for s in SEEDS
           if not os.path.exists(f"models/{m}_part0_seed{s}.pt")]
if missing:
    raise SystemExit("Train these first: " + ", ".join(missing))

# ---------- 2. the validation ECGs that BOTH kinds of model can read ----------
graphs = torch.load("data/processed/part0_graphs.pt")
val_graphs = [g for g in graphs if g["split"] == "validation"]
rows = [g["row"] for g in val_graphs]
answers = torch.cat([g["y"] for g in val_graphs]).numpy()
patients = np.array([g["patient_id"] for g in val_graphs])
signals = np.load("data/processed/part0_signals.npy", mmap_mode="r")
info = np.load("data/processed/part0_age_sex.npy")
age_sex = scale_age_sex(torch.from_numpy(info[:, 0]), torch.from_numpy(info[:, 1]))
print(f"Comparing {NAME_A} and {NAME_B} | validation ECGs:", len(rows),
      "| patients:", len(set(patients)))


def scores_of(name, seed):
    """Scores between 0 and 1 for every validation ECG, from one saved model."""
    kinds = {"cnn": ECGNet, "cnn_agesex": ECGNetAgeSex,
             "gnn": ECGGraphNet, "gnn_agesex": ECGGraphNetAgeSex, "rgnn": ECGGraphNetTypes}
    model = kinds[name]().to(device)
    model.load_state_dict(torch.load(f"models/{name}_part0_seed{seed}.pt", map_location=device))
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(rows), BATCH):
            some_rows = rows[start:start + BATCH]
            a = age_sex[some_rows].to(device)
            if name.startswith("cnn"):
                x = torch.from_numpy(np.array(signals[some_rows], dtype="float32")).to(device)
                s = model(x, a) if name == "cnn_agesex" else model(x)
            else:
                batch = val_graphs[start:start + BATCH]
                x, links, owner = join(batch, device)
                if name == "gnn_agesex":
                    s = model(x, links, owner, a)
                elif name == "rgnn":
                    s = model(x, links, owner, link_types(batch, device))
                else:
                    s = model(x, links, owner)
            out.append(torch.sigmoid(s).cpu().numpy())
    return np.concatenate(out)


def pr_auc(y, s):
    return np.array([average_precision_score(y[:, i], s[:, i]) for i in range(6)])


scores = {(m, seed): scores_of(m, seed) for m in [A, B] for seed in SEEDS}

# ---------- 3. one line per seed ----------
lines = []
for seed in SEEDS:
    first = pr_auc(answers, scores[(A, seed)]).mean()
    second = pr_auc(answers, scores[(B, seed)]).mean()
    lines.append({"seed": seed, NAME_A: round(first, 3), NAME_B: round(second, 3),
                  f"{NAME_B}_minus_{NAME_A}": round(second - first, 3)})
per_seed = pd.DataFrame(lines)
print("\nMean validation PR-AUC, seed by seed")
print(per_seed.to_string(index=False))


def averaged(model, y, picked):
    """PR-AUC per problem, averaged over the seeds."""
    return np.mean([pr_auc(y, scores[(model, s)][picked]) for s in SEEDS], axis=0)


# ---------- 4. error margin: re-draw the PATIENTS many times ----------
# a patient with two ECGs stays together, like in the split
everyone = np.arange(len(rows))
ecgs_of = [everyone[patients == p] for p in np.unique(patients)]
rng = np.random.default_rng(0)
differences = []
for repeat in range(REPEATS):
    chosen = rng.integers(0, len(ecgs_of), len(ecgs_of))      # same number of patients, with repeats
    picked = np.concatenate([ecgs_of[c] for c in chosen])
    y = answers[picked]
    if (y.sum(axis=0) == 0).any():                           # a problem with no sick case: skip
        continue
    diff = averaged(B, y, picked) - averaged(A, y, picked)
    differences.append(np.append(diff, diff.mean()))
    if (repeat + 1) % 200 == 0:
        print("  re-draws done:", repeat + 1)
differences = np.array(differences)

# ---------- 5. the final table ----------
first_all = averaged(A, answers, everyone)
second_all = averaged(B, answers, everyone)
low, high = np.percentile(differences, [2.5, 97.5], axis=0)
table = pd.DataFrame({
    "problem": LABELS + ["MEAN"],
    NAME_A: np.append(first_all, first_all.mean()).round(3),
    NAME_B: np.append(second_all, second_all.mean()).round(3),
    "difference": np.append(second_all - first_all, second_all.mean() - first_all.mean()).round(3),
    "low_95": low.round(3),
    "high_95": high.round(3),
})
table["clear?"] = np.where(table["low_95"] > 0, f"{NAME_B} better",
                           np.where(table["high_95"] < 0, f"{NAME_A} better", "not clear"))
print(f"\nAveraged over seeds {SEEDS}, with a 95% margin from {len(differences)} re-draws")
print("difference =", NAME_B, "minus", NAME_A)
print(table.to_string(index=False))

# file names: the first comparison (cnn vs gnn) keeps its old names
end = "" if (A, B) == ("cnn", "gnn") else f"_{A}_vs_{B}"
per_seed.to_csv(f"results/tables/seeds_part0{end}.csv", index=False)
table.to_csv(f"results/tables/bootstrap_part0{end}.csv", index=False)
print(f"\nSaved results/tables/seeds_part0{end}.csv and results/tables/bootstrap_part0{end}.csv")