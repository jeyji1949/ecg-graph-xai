import h5py
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import neurokit2 as nk
import numpy as np
from scipy.signal import butter, sosfiltfilt

EXAM_ID = 389748          # the RBBB example. Normal example: 1126697
LEADS = ["DI", "DII", "DIII", "AVR", "AVL", "AVF",
         "V1", "V2", "V3", "V4", "V5", "V6"]
WAVES = ["P", "QRS", "T"]
COLORS = {"P": "green", "QRS": "red", "T": "purple"}


# ---------- 1. open and clean the ECG ----------
with h5py.File("data/raw/exams_part0.hdf5", "r") as file:
    ids = file["exam_id"][:]
    ecg = file["tracings"][np.where(ids == EXAM_ID)[0][0]]
positions = np.where(np.any(ecg != 0, axis=1))[0]
ecg = ecg[positions[0]:positions[-1] + 1]
band_filter = butter(3, [0.5, 40], btype="bandpass", fs=400, output="sos")
ecg = sosfiltfilt(band_filter, ecg, axis=0)

# ---------- 2. find the big spikes (R) on DII ----------
padded = np.pad(ecg[:, 1], 400, mode="reflect")
_, info = nk.ecg_peaks(padded, sampling_rate=400)
peaks = info["ECG_R_Peaks"] - 400
peaks = peaks[(peaks >= 0) & (peaks < len(ecg))]
gaps = np.diff(peaks) / 400                      # seconds between beats

# ---------- 3. make the boxes (complete beats only) ----------
beats = []
for i, r in enumerate(peaks):
    gap_before = gaps[i - 1] if i > 0 else np.median(gaps)
    gap_after = gaps[i] if i < len(gaps) else np.median(gaps)
    boxes = {"P": (r - int(min(0.40, 0.45 * gap_before) * 400), r - 36),
             "QRS": (r - 32, r + 44),
             "T": (r + 48, r + int(min(0.42, 0.55 * gap_after) * 400))}
    if boxes["P"][0] >= 0 and boxes["T"][1] <= len(ecg):
        beats.append({"boxes": boxes, "gap": gap_before})

# ---------- 4. make the dots (nodes) ----------
nodes = []
number_of = {}                                   # (beat, lead, wave) -> dot number
for b, beat in enumerate(beats):
    for lead_index, lead in enumerate(LEADS):
        for wave in WAVES:
            start, end = beat["boxes"][wave]
            piece = ecg[start:end, lead_index]
            # stretch or squeeze every piece to 64 numbers
            shape = np.interp(np.linspace(0, 1, 64),
                              np.linspace(0, 1, len(piece)), piece)
            number_of[(b, lead, wave)] = len(nodes)
            nodes.append({"beat": b, "lead": lead, "wave": wave,
                          "shape": shape, "gap": beat["gap"]})

# ---------- 5. make the links (edges) ----------
links_along_lead, links_between_leads, links_between_beats = [], [], []
for b in range(len(beats)):
    for lead in LEADS:                           # link 1: P - QRS - T
        links_along_lead.append((number_of[(b, lead, "P")], number_of[(b, lead, "QRS")]))
        links_along_lead.append((number_of[(b, lead, "QRS")], number_of[(b, lead, "T")]))
    for wave in WAVES:                           # link 2: same wave, every pair of leads
        for i in range(12):
            for j in range(i + 1, 12):
                links_between_leads.append((number_of[(b, LEADS[i], wave)],
                                            number_of[(b, LEADS[j], wave)]))
    if b + 1 < len(beats):                       # link 3: same dot, next beat
        for lead in LEADS:
            for wave in WAVES:
                links_between_beats.append((number_of[(b, lead, wave)],
                                            number_of[(b + 1, lead, wave)]))

print("Exam:", EXAM_ID)
print("Complete beats:", len(beats))
print("Dots:", len(nodes))
print("Links along a lead:", len(links_along_lead))
print("Links between leads:", len(links_between_leads))
print("Links between beats:", len(links_between_beats))
print("One dot:", nodes[0]["wave"], nodes[0]["lead"],
      "| numbers in shape:", len(nodes[0]["shape"]),
      "| time since previous beat:", round(float(nodes[0]["gap"]), 2), "s")

first = 1 if len(beats) > 2 else 0               # a beat to show

# ---------- picture 1: what is inside the 36 dots ----------
figure, axes = plt.subplots(12, 3, figsize=(8, 14), sharex=True)
for row, lead in enumerate(LEADS):
    for column, wave in enumerate(WAVES):
        node = nodes[number_of[(first, lead, wave)]]
        axis = axes[row, column]
        axis.plot(node["shape"], color=COLORS[wave])
        limit = np.abs(ecg[:, row]).max()        # same scale for the 3 waves of a lead
        axis.set_ylim(-limit, limit)
        axis.set_xticks([])
        axis.set_yticks([])
        if row == 0:
            axis.set_title(wave)
        if column == 0:
            axis.set_ylabel(lead, rotation=0, labelpad=20)
figure.suptitle("Inside the 36 dots of one beat (exam " + str(EXAM_ID) + ")")
plt.tight_layout()
plt.savefig("results/figures/graph_dots.png", dpi=110)


def draw_link(axis, start, end, color, bend=0.0, strength=1.0):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-", color=color,
                                   alpha=strength,
                                   connectionstyle="arc3,rad=" + str(bend)))


# ---------- picture 2: one beat as a graph ----------
figure, axis = plt.subplots(figsize=(11, 12))
place = {}
for row, lead in enumerate(LEADS):
    for column, wave in enumerate(WAVES):
        number = number_of[(first, lead, wave)]
        place[number] = (column * 4, 11 - row)
        axis.scatter(*place[number], s=450, color=COLORS[wave], zorder=3)
        axis.text(*place[number], lead, color="white", ha="center",
                  va="center", fontsize=8, zorder=4)
for a, b in links_along_lead:
    if a in place:
        draw_link(axis, place[a], place[b], "black")
for a, b in links_between_leads:
    if a in place:
        draw_link(axis, place[a], place[b], "orange", bend=0.3, strength=0.35)
for column, wave in enumerate(WAVES):
    axis.text(column * 4, 11.8, wave, ha="center", fontsize=14, color=COLORS[wave])
axis.set_xlim(-3.5, 11.5)
axis.set_ylim(-1, 12.3)
axis.axis("off")
axis.set_title("One beat: black = along a lead, orange = between leads")
plt.savefig("results/figures/graph_one_beat.png", dpi=110)

# ---------- picture 3: three beats in a row (lead V1 only) ----------
figure, axis = plt.subplots(figsize=(13, 3))
place = {}
for b in range(min(3, len(beats))):
    for column, wave in enumerate(WAVES):
        number = number_of[(b, "V1", wave)]
        place[number] = (b * 4 + column, 0)
        axis.scatter(*place[number], s=700, color=COLORS[wave], zorder=3)
        axis.text(*place[number], wave, color="white", ha="center",
                  va="center", fontsize=8, zorder=4)
    axis.text(b * 4 + 1, -0.8, "beat " + str(b + 1), ha="center")
for a, b in links_along_lead:
    if a in place:
        draw_link(axis, place[a], place[b], "black")
for a, b in links_between_beats:
    if a in place and b in place:
        draw_link(axis, place[a], place[b], "blue", bend=-0.4, strength=0.7)
axis.set_xlim(-1, 11)
axis.set_ylim(-1.2, 1.5)
axis.axis("off")
axis.set_title("Lead V1: black = same beat, blue = same wave in the next beat")
plt.savefig("results/figures/graph_beats.png", dpi=110)
plt.show()
