import pandas as pd

exams = pd.read_csv("data/raw/exams.csv")

labels = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]

print("Exams:", len(exams))
print("Patients:", exams["patient_id"].nunique())

print("\nExams with each problem:")
print(exams[labels].sum())

print("\nPatients with each problem:")
print(exams.groupby("patient_id")[labels].max().sum())

print("\nNumber of problems per exam:")
print(exams[labels].sum(axis=1).value_counts())

no_label = exams[labels].sum(axis=1) == 0
not_normal = exams["normal_ecg"] == False
print("\nNo label but NOT normal:", (no_label & not_normal).sum())
print("\nProblems per zip file:")
print(exams.groupby("trace_file")[labels].sum().to_string())