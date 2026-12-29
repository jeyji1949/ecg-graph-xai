import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
from scipy.signal import butter, sosfiltfilt
import h5py

examples = {"Normal": 1126697, "RBBB": 389748}
colors = {"P": "green", "QRS": "red", "T": "purple"}
wave_keys = {"P": ("ECG_P_Onsets", "ECG_P_Offsets"),
             "QRS": ("ECG_R_Onsets", "ECG_R_Offsets"),
             "T": ("ECG_T_Onsets", "ECG_T_Offsets")}
# fixed windows: seconds before (-) and after (+) the R peak
fixed_windows = {"P": (-0.28, -0.09), "QRS": (-0.08, 0.09), "T": (0.12, 0.42)}
# each choice: (name, highest frequency kept, method)
choices = [("A: dwt, up to 100 Hz", 100, "dwt"),
           ("B: dwt, up to 40 Hz", 40, "dwt"),
           ("C: cwt, up to 40 Hz", 40, "cwt"),
           ("D: fixed windows", 100, "fixed")]


def load_ecg(exam_id):
    """Open one ECG and remove the zeros."""
    with h5py.File("data/raw/exams_part0.hdf5", "r") as file:
        ids = file["exam_id"][:]
        ecg = file["tracings"][np.where(ids == exam_id)[0][0]]
    positions = np.where(np.any(ecg != 0, axis=1))[0]
    return ecg[positions[0]:positions[-1] + 1]


def clean(ecg, highest):
    band_filter = butter(3, [0.5, highest], btype="bandpass", fs=400, output="sos")
    return sosfiltfilt(band_filter, ecg, axis=0)


def find_waves(lead_II, method):
    """Return R peaks and the start/end of each wave (in samples)."""
    padded = np.pad(lead_II, 400, mode="reflect")
    _, info = nk.ecg_peaks(padded, sampling_rate=400)
    peaks = info["ECG_R_Peaks"]
    real_peaks = peaks[(peaks >= 400) & (peaks < 400 + len(lead_II))] - 400

    waves = {}
    if method == "fixed":
        for name, (before, after) in fixed_windows.items():
            starts = real_peaks + before * 400
            ends = real_peaks + after * 400
            waves[name] = (starts, ends)
    else:
        _, found = nk.ecg_delineate(padded, peaks, sampling_rate=400, method=method)
        for name, (start_key, end_key) in wave_keys.items():
            starts = np.array(found[start_key], dtype=float) - 400
            ends = np.array(found[end_key], dtype=float) - 400
            n = min(len(starts), len(ends))
            waves[name] = (starts[:n], ends[:n])

    for name, (starts, ends) in waves.items():
        keep = (starts >= 0) & (ends < len(lead_II)) & (ends > starts)
        waves[name] = (starts[keep], ends[keep])
    return real_peaks, waves


figure, axes = plt.subplots(len(choices), 2, figsize=(14, 13))
for column, (exam_name, exam_id) in enumerate(examples.items()):
    ecg = load_ecg(exam_id)
    seconds = np.arange(len(ecg)) / 400
    print(exam_name)
    for row, (choice_name, highest, method) in enumerate(choices):
        filtered = clean(ecg, highest)
        peaks, waves = find_waves(filtered[:, 1], method)   # lead DII
        middle = peaks[len(peaks) // 2] / 400                # one beat to zoom on

        axis = axes[row, column]
        axis.plot(seconds, filtered[:, 6], color="black", label="V1")
        axis.plot(seconds, filtered[:, 1], color="gray", linewidth=0.8, label="DII")
        widths = []
        for name, (starts, ends) in waves.items():
            for start, end in zip(starts, ends):
                axis.axvspan(start / 400, end / 400, color=colors[name], alpha=0.25)
            if len(starts) > 0:
                width = np.median(ends - starts) / 400
                widths.append(name + " " + str(round(float(width), 3)))
        axis.set_xlim(middle - 0.35, middle + 0.5)
        axis.set_title(exam_name + " | " + choice_name)
        print("  ", choice_name, "->", ", ".join(widths))

axes[0, 0].legend()
plt.tight_layout()
plt.savefig("results/figures/cuts_compare.png", dpi=130)
plt.show()
