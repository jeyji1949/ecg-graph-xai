import h5py
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

exams = pd.read_csv("data/raw/exams.csv")
part0 = exams[exams["trace_file"] == "exams_part0.hdf5"]
labels = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
one_problem = part0[part0[labels].sum(axis=1) == 1]      # only one of the six

normal_id = 1126697
af_id = one_problem[one_problem["AF"]]["exam_id"].iloc[0]
rbbb_id = one_problem[one_problem["RBBB"]]["exam_id"].iloc[0]


def load_lead_II(exam_id):
    """Open one ECG, remove the zeros, clean it, return lead DII."""
    with h5py.File("data/raw/exams_part0.hdf5", "r") as file:
        ids = file["exam_id"][:]
        ecg = file["tracings"][np.where(ids == exam_id)[0][0]]
    positions = np.where(np.any(ecg != 0, axis=1))[0]
    ecg_real = ecg[positions[0]:positions[-1] + 1]
    band_filter = butter(3, [0.5, 40], btype="bandpass", fs=400, output="sos")
    return sosfiltfilt(band_filter, ecg_real, axis=0)[:, 1]


def find_spikes(signal):
    """Find the R peaks, with mirrored edges."""
    padded = np.pad(signal, 400, mode="reflect")
    _, info = nk.ecg_peaks(padded, sampling_rate=400)
    peaks = info["ECG_R_Peaks"] - 400
    return peaks[(peaks >= 0) & (peaks < len(signal))]


def show(axis, name, exam_id):
    signal = load_lead_II(exam_id)
    peaks = find_spikes(signal)
    gaps = np.diff(peaks) / 400
    variation = 100 * gaps.std() / gaps.mean()           # how unequal the gaps are
    print(name, "| exam", exam_id, "| spikes:", len(peaks),
          "| heart rate:", round(60 / gaps.mean()),
          "| gap variation:", round(variation, 1), "%")
    seconds = np.arange(len(signal)) / 400
    axis.plot(seconds, signal, linewidth=0.8)
    axis.plot(seconds[peaks], signal[peaks], "ro")
    axis.set_title(name + " (exam " + str(exam_id) + ")")


figure, (top, middle, bottom) = plt.subplots(3, 1, figsize=(15, 10))
show(top, "Normal", normal_id)
show(middle, "AF", af_id)
show(bottom, "RBBB", rbbb_id)
bottom.set_xlabel("Time (seconds)")
plt.tight_layout()
plt.savefig("results/figures/sick_test.png", dpi=150)
plt.show()