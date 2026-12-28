import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

exams = pd.read_csv("data/raw/exams.csv")

# pick one normal exam that is stored in part 0
is_part0 = exams["trace_file"] == "exams_part0.hdf5"
is_normal = exams["normal_ecg"] == True
chosen = exams[is_part0 & is_normal].iloc[0]

with h5py.File("data/raw/exams_part0.hdf5", "r") as file:
    ids = file["exam_id"][:]
    row = np.where(ids == chosen["exam_id"])[0][0]   # find the matching row
    ecg = file["tracings"][row]                      # shape (4096, 12)
    print("Last exam_id in file:", ids[-1])
    print("Is it in exams.csv?", ids[-1] in exams["exam_id"].values)

lead_II = ecg[:, 1]                    # column 0 is DI, column 1 is DII
seconds = np.arange(4096) / 400        # 400 points per second

print("Exam:", chosen["exam_id"], "| age:", chosen["age"], "| male:", chosen["is_male"])

plt.figure(figsize=(15, 4))
plt.plot(seconds, lead_II, linewidth=0.8)
plt.title("Lead DII, normal exam " + str(chosen["exam_id"]))
plt.xlabel("Time (seconds)")
plt.ylabel("Signal value")
plt.tight_layout()
plt.savefig("results/figures/first_ecg.png", dpi=150)
plt.show()