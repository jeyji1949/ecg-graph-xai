import h5py
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
from scipy.signal import butter, sosfiltfilt

normal_id = 1126697
rbbb_id = 389748


def load_ecg(exam_id):
    """Open one ECG and remove the zeros."""
    with h5py.File("data/raw/exams_part0.hdf5", "r") as file:
        ids = file["exam_id"][:]
        ecg = file["tracings"][np.where(ids == exam_id)[0][0]]
    positions = np.where(np.any(ecg != 0, axis=1))[0]
    return ecg[positions[0]:positions[-1] + 1]


def clean(signal, highest):
    """Keep frequencies between 0.5 Hz and 'highest' Hz."""
    band_filter = butter(3, [0.5, highest], btype="bandpass", fs=400, output="sos")
    return sosfiltfilt(band_filter, signal, axis=0)


def cut_beats(exam_id):
    """Return all complete V1 beats of one ECG."""
    ecg = load_ecg(exam_id)

    # find the spikes on lead DII (column 1)
    lead_II = clean(ecg, 40)[:, 1]
    padded = np.pad(lead_II, 400, mode="reflect")
    _, info = nk.ecg_peaks(padded, sampling_rate=400)
    peaks = info["ECG_R_Peaks"] - 400

    # cut lead V1 (column 6) at the same moments; all leads are recorded together
    lead_V1 = clean(ecg, 100)[:, 6]          # 100 Hz keeps small sharp details
    before, after = 100, 180                 # 0.25 s before, 0.45 s after
    beats = [lead_V1[p - before:p + after] for p in peaks
             if p - before >= 0 and p + after <= len(lead_V1)]
    return np.stack(beats)


time = (np.arange(280) - 100) / 400          # 0 = the spike found on DII
figure, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for axis, name, exam_id in zip(axes, ["Normal", "RBBB"], [normal_id, rbbb_id]):
    beats = cut_beats(exam_id)
    print(name, "| complete beats:", len(beats))
    axis.plot(time, beats.T, color="gray", alpha=0.3, linewidth=0.8)
    axis.plot(time, beats.mean(axis=0), color="red", linewidth=2)
    axis.set_title(name + ", lead V1 (red = average beat)")
    axis.set_xlabel("Seconds from the spike")
    axis.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("results/figures/v1_compare.png", dpi=150)
plt.show()