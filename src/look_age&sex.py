import pandas as pd

LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]

# age and sex of every recording, and its group (train / validation / test)
exams = pd.read_csv("data/raw/exams.csv")
splits = pd.read_csv("data/processed/splits.csv")
table = exams.merge(splits[["exam_id", "split"]], on="exam_id")

# we only LOOK at the training group, so validation and test stay untouched
train = table[table["split"] == "train"]
print("Training recordings:", len(train))

# ---------- 1. are the values clean? ----------
print("\nMissing age:", int(train["age"].isna().sum()), "| missing sex:", int(train["is_male"].isna().sum()))
print("Age: smallest", train["age"].min(), "| middle", train["age"].median(), "| largest", train["age"].max())
print("Recordings with age below 18:", int((train["age"] < 18).sum()),
      "| above 100:", int((train["age"] > 100).sum()))
print("Men:", f"{train['is_male'].mean():.0%}")

# ---------- 2. age and sex for each problem ----------
lines = []
for name in LABELS:
    sick = train[train[name] == True]
    lines.append({"group": name, "recordings": len(sick),
                  "middle_age": sick["age"].median(), "men": f"{sick['is_male'].mean():.0%}"})
none = train[~train[LABELS].any(axis=1)]          # none of the 6 problems
lines.append({"group": "none of the 6", "recordings": len(none),
              "middle_age": none["age"].median(), "men": f"{none['is_male'].mean():.0%}"})
print("\nAge and sex by problem (training group only)")
print(pd.DataFrame(lines).to_string(index=False))