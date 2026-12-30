import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]

# the answers, and the group (train / validation / test) of every recording
exams = pd.read_csv("data/raw/exams.csv").set_index("exam_id")
splits = pd.read_csv("data/processed/splits.csv").set_index("exam_id")

# the same filter as for the graph, so that CNN and GNN get the same signal
band_filter = butter(3, [0.5, 40], btype="bandpass", fs=400, output="sos")

with h5py.File("data/raw/exams_part0.hdf5", "r") as file:
    ids = file["exam_id"][:]
    rows = [i for i, exam_id in enumerate(ids) if exam_id in exams.index]   # drops the filler row
    print("Recordings to prepare:", len(rows))

    # a big table on disk, filled one recording at a time (so memory stays free)
    signals = np.lib.format.open_memmap("data/processed/part0_signals.npy", mode="w+",
                                        dtype="float16", shape=(len(rows), 12, 4096))
    for number, row in enumerate(rows):
        ecg = file["tracings"][row]                              # 4096 x 12
        real = np.where(np.any(ecg != 0, axis=1))[0]             # where the signal is not zero
        if len(real) > 100:
            start, end = real[0], real[-1] + 1
            ecg[start:end] = sosfiltfilt(band_filter, ecg[start:end], axis=0)
        signals[number] = ecg.T                                  # 12 leads x 4096 moments
        if number % 2000 == 0:
            print("  done", number)
    signals.flush()

chosen = ids[rows]
answers = exams.loc[chosen, LABELS].to_numpy().astype("float32")
info = exams.loc[chosen, ["age", "is_male"]].to_numpy().astype("float32")
groups = splits.loc[chosen, "split"].to_numpy().astype(str)

np.save("data/processed/part0_labels.npy", answers)
np.save("data/processed/part0_age_sex.npy", info)
np.save("data/processed/part0_split.npy", groups)

# check what we made
print("\nSignals:", signals.shape, "| answers:", answers.shape)
print("Any broken number?", bool(~np.isfinite(signals[:]).all()))
table = pd.DataFrame(answers, columns=LABELS)
table["split"] = groups
print("\nRecordings per group:")
print(table["split"].value_counts().to_string())
print("\nRecordings with each problem:")
print(table.groupby("split")[LABELS].sum().astype(int).to_string())