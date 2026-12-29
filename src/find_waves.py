import h5py
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
from scipy.signal import butter, sosfiltfilt

examples = {"Normal": 1126697, "RBBB": 389748}
colors = {"P": "green", "QRS": "red", "T": "purple"}
# the names NeuroKit2 uses for the start and end of each wave
wave_keys = {"P": ("ECG_P_Onsets", "ECG_P_Offsets"),
             "QRS": ("ECG_R_Onsets", "ECG_R_Offsets"),
             "T": ("ECG_T_Onsets", "ECG_T_Offsets")}


def load_clean_ecg(exam_id):
    """Open one ECG, remove the zeros, keep 0.5 to 100 Hz."""
    with h5py.File("data/raw/exams_part0.hdf5", "r") as file:
        ids = file["exam_id"][:]
        ecg = file["tracings"][np.where(ids == exam_id)[0][0]]
    positions = np.where(np.any(ecg != 0, axis=1))[0]
    ecg = ecg[positions[0]:positions[-1] + 1]
    band_filter = butter(3, [0.5, 100], btype="bandpass", fs=400, output="sos")
    return sosfiltfilt(band_filter, ecg, axis=0)


def find_waves(lead_II):
    """Return the start and end of every P, QRS and T (in samples)."""
    padded = np.pad(lead_II, 400, mode="reflect")
    cleaned = nk.ecg_clean(padded, sampling_rate=400, powerline=60)   # Brazil: 60 Hz
    _, info = nk.ecg_peaks(cleaned, sampling_rate=400)
    _, found = nk.ecg_delineate(cleaned, info["ECG_R_Peaks"],
                                sampling_rate=400, method="dwt")
    waves = {}
    for name, (start_key, end_key) in wave_keys.items():
        starts = np.array(found[start_key], dtype=float) - 400
        ends = np.array(found[end_key], dtype=float) - 400
        # keep waves that were fully found and lie inside the real signal
        keep = (starts >= 0) & (ends < len(lead_II)) & (ends > starts)
        waves[name] = (starts[keep], ends[keep])
    return waves


figure, axes = plt.subplots(4, 1, figsize=(15, 12))
row = 0
for exam_name, exam_id in examples.items():
    ecg = load_clean_ecg(exam_id)
    waves = find_waves(ecg[:, 1])            # found on lead DII
    seconds = np.arange(len(ecg)) / 400

    print(exam_name)
    for name, (starts, ends) in waves.items():
        duration = np.median(ends - starts) / 400
        print("  ", name, "found:", len(starts), "| typical duration:",
              round(float(duration), 3), "s")

    # draw the same cuts on DII and on V1
    for lead_name, column in [("DII", 1), ("V1", 6)]:
        axis = axes[row]
        axis.plot(seconds, ecg[:, column], color="black", linewidth=0.8)
        for name, (starts, ends) in waves.items():
            for start, end in zip(starts, ends):
                axis.axvspan(start / 400, end / 400, color=colors[name], alpha=0.25)
        axis.set_xlim(1, 4)                  # zoom on 3 seconds
        axis.set_title(exam_name + ", lead " + lead_name +
                       "   (green = P, red = QRS, purple = T)")
        row = row + 1

axes[-1].set_xlabel("Time (seconds)")
plt.tight_layout()
plt.savefig("results/figures/waves_check.png", dpi=150)
plt.show()