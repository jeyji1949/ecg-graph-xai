import numpy as np
import pandas as pd

LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
SEED = 42                      # same seed = same split every time

exams = pd.read_csv("data/raw/exams.csv")

# 1. the list of patients, each one only once
patients = np.sort(exams["patient_id"].unique())

# 2. shuffle the list
rng = np.random.default_rng(SEED)
patients = rng.permutation(patients)

# 3. cut it: 70% train, 10% validation, the rest (20%) test
n_train = int(0.70 * len(patients))
n_val = int(0.10 * len(patients))
train = set(patients[:n_train])
val = set(patients[n_train:n_train + n_val])
test = set(patients[n_train + n_val:])

# 4. every recording follows its patient
def group_of(patient):
    if patient in train:
        return "train"
    if patient in val:
        return "validation"
    return "test"

exams["split"] = exams["patient_id"].map(group_of)

# 5. CHECK: no patient may be in two groups
assert exams.groupby("patient_id")["split"].nunique().max() == 1
print("Check passed: no patient is in two groups\n")

# 6. CHECK: how many recordings and patients, and are the problems everywhere?
order = ["train", "validation", "test"]
print("Recordings per group:")
print(exams["split"].value_counts().loc[order].to_string())
print("\nPatients per group:")
print(exams.groupby("split")["patient_id"].nunique().loc[order].to_string())
print("\nRecordings with each problem:")
print(exams.groupby("split")[LABELS].sum().loc[order].to_string())
print("\nSame thing in percent of the group:")
print((exams.groupby("split")[LABELS].mean().loc[order] * 100).round(2).to_string())

# 7. save
exams[["exam_id", "patient_id", "trace_file", "split"]].to_csv(
    "data/processed/splits.csv", index=False)
print("\nSaved data/processed/splits.csv")
