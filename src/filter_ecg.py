import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

exams = pd.read_csv("data/raw/exams.csv")
exam_id = 1126697   # the ECG you already plotted

with h5py.File("data/raw/exams_part0.hdf5", "r") as file:
    ids = file["exam_id"][:]
    row = np.where(ids == exam_id)[0][0]
    ecg = file["tracings"][row]                  # shape (4096, 12)

# 1. remove the zeros added at the start and end
is_real = np.any(ecg != 0, axis=1)               # True if any lead is not zero
positions = np.where(is_real)[0]
ecg_real = ecg[positions[0]:positions[-1] + 1]
print("Real duration:", len(ecg_real) / 400, "seconds")

# 2. band-pass filter: keep 0.5 to 40 Hz
band_filter = butter(3, [0.5, 40], btype="bandpass", fs=400, output="sos")
ecg_clean = sosfiltfilt(band_filter, ecg_real, axis=0)

# 3. compare lead DII before and after
seconds = np.arange(len(ecg_real)) / 400
figure, (top, bottom) = plt.subplots(2, 1, figsize=(15, 7))

top.plot(seconds, ecg_real[:, 1], label="before", linewidth=0.8)
top.plot(seconds, ecg_clean[:, 1], label="after", linewidth=0.8)
top.set_title("Whole recording")
top.legend()

bottom.plot(seconds, ecg_real[:, 1], label="before", linewidth=1)
bottom.plot(seconds, ecg_clean[:, 1], label="after", linewidth=1)
bottom.set_xlim(2.0, 4.0)                        # zoom on 2 seconds
bottom.set_title("Zoom: check that the shapes did not change")
bottom.set_xlabel("Time since start of real signal (seconds)")
bottom.legend()

plt.tight_layout()
plt.savefig("results/figures/filter_check.png", dpi=150)
plt.show()