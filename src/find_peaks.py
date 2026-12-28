import h5py
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
from scipy.signal import butter, sosfiltfilt

exam_id = 1126697

with h5py.File("data/raw/exams_part0.hdf5", "r") as file:
    ids = file["exam_id"][:]
    row = np.where(ids == exam_id)[0][0]
    ecg = file["tracings"][row]

# same cleaning as before
positions = np.where(np.any(ecg != 0, axis=1))[0]
ecg_real = ecg[positions[0]:positions[-1] + 1]
band_filter = butter(3, [0.5, 40], btype="bandpass", fs=400, output="sos")
lead_II = sosfiltfilt(band_filter, ecg_real, axis=0)[:, 1]

# find the QRS spikes (their top point is called the R peak)
# add a mirrored second on each side, so edge spikes are not missed
extra = 400                                  # 400 samples = 1 second
padded = np.pad(lead_II, extra, mode="reflect")
_, info = nk.ecg_peaks(padded, sampling_rate=400)
peaks = info["ECG_R_Peaks"] - extra          # back to original positions
peaks = peaks[(peaks >= 0) & (peaks < len(lead_II))]   # drop mirrored ones

gaps = np.diff(peaks) / 400                 # seconds between neighbours
print("Number of spikes:", len(peaks))
print("Gaps (s):", np.round(gaps, 3))
print("Heart rate:", round(60 / gaps.mean()), "beats per minute")

seconds = np.arange(len(lead_II)) / 400
plt.figure(figsize=(15, 4))
plt.plot(seconds, lead_II, linewidth=0.8)
plt.plot(seconds[peaks], lead_II[peaks], "ro", label="found spikes")
plt.xlabel("Time (seconds)")
plt.legend()
plt.tight_layout()
plt.savefig("results/figures/r_peaks.png", dpi=150)
plt.show()