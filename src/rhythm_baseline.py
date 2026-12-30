import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

# ---------- 1. the same validation ECGs as the CNN and GNN comparison ----------
graphs = torch.load("data/processed/part0_graphs.pt")
val_graphs = [g for g in graphs if g["split"] == "validation"]
answers = pd.DataFrame(torch.cat([g["y"] for g in val_graphs]).numpy(),
                       columns=["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"])

# ---------- 2. two numbers per ECG, taken from the beats ----------
# every beat has 36 dots with the same "time since previous beat", so we keep one per beat
mean_gap, variation = [], []
for g in val_graphs:
    gaps = g["gap"][::36].numpy()                       # one value per beat, in seconds
    mean_gap.append(gaps.mean())                        # slow heart = long gaps
    variation.append(gaps.std() / gaps.mean())          # irregular heart = gaps that change
answers["mean_gap"] = mean_gap
answers["variation"] = variation

# ---------- 3. what the numbers look like ----------
print("Average time between beats (seconds), middle value:")
print(f"  SB ECGs: {answers.loc[answers.SB == 1, 'mean_gap'].median():.2f}"
      f" | ST ECGs: {answers.loc[answers.ST == 1, 'mean_gap'].median():.2f}"
      f" | all others: {answers.loc[(answers.SB == 0) & (answers.ST == 0), 'mean_gap'].median():.2f}")
print("How much the gaps change (0 = perfectly regular), middle value:")
print(f"  AF ECGs: {answers.loc[answers.AF == 1, 'variation'].median():.2f}"
      f" | others: {answers.loc[answers.AF == 0, 'variation'].median():.2f}")

# ---------- 4. use ONE number as the score, nothing is trained ----------
# the direction comes from medicine, decided before looking at the results:
# SB = slow (long gap), ST = fast (short gap), AF = irregular (high variation)
rules = {"SB": answers["mean_gap"], "ST": -answers["mean_gap"], "AF": answers["variation"]}
models = pd.read_csv("results/tables/bootstrap_part0.csv").set_index("problem")

print("\nValidation PR-AUC on the same", len(val_graphs), "ECGs")
print("problem  one number            score   CNN    GNN    (CNN and GNN: average of 3 seeds)")
lines = []
for problem, score in rules.items():
    value = average_precision_score(answers[problem], score)
    used = "mean gap" if problem != "AF" else "gap variation"
    print(f"{problem:7s}  {used:20s}  {value:.3f}   {models.loc[problem, 'CNN']:.3f}  "
          f"{models.loc[problem, 'GNN']:.3f}")
    lines.append({"problem": problem, "one_number": used, "PR_AUC": round(value, 3),
                  "CNN": models.loc[problem, "CNN"], "GNN": models.loc[problem, "GNN"]})
pd.DataFrame(lines).to_csv("results/tables/rhythm_baseline_part0.csv", index=False)
print("\nSaved results/tables/rhythm_baseline_part0.csv")