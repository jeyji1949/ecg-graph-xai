import h5py
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

labels = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]

# Step 1: for each problem, pick one exam that has ONLY that problem
exams = pd.read_csv("data/raw/exams.csv")
exams = exams[exams["trace_file"] == "exams_part0.hdf5"]
only_one = exams[exams[labels].sum(axis=1) == 1]

with h5py.File("data/raw/exams_part0.hdf5", "r") as file:
    ids = file["exam_id"][:]
    figure, axes = plt.subplots(3, 2, figsize=(14, 10))

    for axis, label in zip(axes.flat, labels):
        exam_id = only_one[only_one[label] == True]["exam_id"].iloc[0]

        # Step 2: open the ECG, remove the zeros, remove noise
        ecg = file["tracings"][np.where(ids == exam_id)[0][0]]
        positions = np.where(np.any(ecg != 0, axis=1))[0]
        ecg = ecg[positions[0]:positions[-1] + 1]
        band_filter = butter(3, [0.5, 40], btype="bandpass", fs=400, output="sos")
        ecg = sosfiltfilt(band_filter, ecg, axis=0)

        # Step 3: find the big spikes (R) on lead DII
        padded = np.pad(ecg[:, 1], 400, mode="reflect")
        _, info = nk.ecg_peaks(padded, sampling_rate=400)
        peaks = (info["ECG_R_Peaks"] - 400) / 400                 # in seconds
        peaks = peaks[(peaks >= 0) & (peaks < len(ecg) / 400)]

        # Step 4: take one beat in the middle
        middle = len(peaks) // 2
        r = peaks[middle]
        gap_before = r - peaks[middle - 1]
        gap_after = peaks[middle + 1] - r

        # Step 5: draw the boxes. They shrink when the heart is fast.
        p_start = r - min(0.40, 0.45 * gap_before)
        t_end = r + min(0.42, 0.55 * gap_after)
        boxes = [(p_start, r - 0.09, "green"),       # P
                 (r - 0.08, r + 0.11, "red"),        # QRS
                 (r + 0.12, t_end, "purple")]        # T

        seconds = np.arange(len(ecg)) / 400
        axis.plot(seconds, ecg[:, 6], color="black", label="V1")
        axis.plot(seconds, ecg[:, 1], color="gray", label="DII")
        names = ["P", "QRS", "T"]
        for name, (start, end, color) in zip(names, boxes):
            axis.axvspan(start, end, color=color, alpha=0.25)
            # write the wave name at the top of its box
            axis.text((start + end) / 2, 0.92, name, color=color, fontsize=13,
                      fontweight="bold", ha="center",
                      transform=axis.get_xaxis_transform())
        axis.set_xlim(r - 0.5, r + 0.6)
        axis.set_title(label + "  (exam " + str(exam_id) + ")")

axes[0, 0].legend()
plt.tight_layout()
plt.savefig("results/figures/boxes_check.png", dpi=130)
plt.show()