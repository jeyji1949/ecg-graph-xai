import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]

# ---------- 1. the same recordings as the CNN and GNN ----------
info = np.load("data/processed/part0_age_sex.npy")        # column 0 = age, column 1 = is_male
answers = np.load("data/processed/part0_labels.npy")
split = np.load("data/processed/part0_split.npy")
skipped = set(pd.read_csv("data/processed/part0_skipped.csv")["row"])
has_graph = np.array([row not in skipped for row in range(len(split))])

train = np.where((split == "train") & has_graph)[0]
val = np.where((split == "validation") & has_graph)[0]   # the same 2,045 ECGs as before
print("train:", len(train), "| validation:", len(val))

# age in decades (65 years -> 6.5), so that one step = 10 years
inputs = np.column_stack([info[:, 0] / 10, info[:, 1]])

# ---------- 2. one small model per problem: logistic regression ----------
models = pd.read_csv("results/tables/bootstrap_part0.csv").set_index("problem")
lines = []
print("\nproblem  older (x per 10 years)  men vs women   PR-AUC   CNN    GNN    random")
for i, name in enumerate(LABELS):
    model = LogisticRegression()
    model.fit(inputs[train], answers[train, i])           # learns from training ECGs only
    score = model.predict_proba(inputs[val])[:, 1]
    value = average_precision_score(answers[val, i], score)
    older, men = np.exp(model.coef_[0])                   # odds ratios
    print(f"{name:7s}  x{older:4.2f}                  x{men:4.2f}         {value:.3f}   "
          f"{models.loc[name, 'CNN']:.3f}  {models.loc[name, 'GNN']:.3f}  {answers[val, i].mean():.3f}")
    lines.append({"problem": name, "odds_per_10_years": round(older, 2), "odds_men": round(men, 2),
                  "PR_AUC_age_sex": round(value, 3), "CNN": models.loc[name, "CNN"],
                  "GNN": models.loc[name, "GNN"], "random": round(answers[val, i].mean(), 3)})

table = pd.DataFrame(lines)
print(f"MEAN     {'':37s}{table['PR_AUC_age_sex'].mean():.3f}   "
      f"{models.loc['MEAN', 'CNN']:.3f}  {models.loc['MEAN', 'GNN']:.3f}")
table.to_csv("results/tables/age_sex_baseline_part0.csv", index=False)
print("\nSaved results/tables/age_sex_baseline_part0.csv")