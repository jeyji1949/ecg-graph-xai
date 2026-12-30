import h5py
import matplotlib.pyplot as plt
import networkx as nx
import neurokit2 as nk
import numpy as np
import pandas as pd
from pyvis.network import Network
from scipy.signal import butter, sosfiltfilt

EXAM_ID = 389748          # the RBBB example. Normal example: 1126697
LEADS = ["DI", "DII", "DIII", "AVR", "AVL", "AVF",
         "V1", "V2", "V3", "V4", "V5", "V6"]
WAVES = ["P", "QRS", "T"]
COLORS = {"P": "green", "QRS": "red", "T": "purple"}


# ---------- 0. who is this recording? ----------
exams = pd.read_csv("data/raw/exams.csv")
row = exams[exams["exam_id"] == EXAM_ID].iloc[0]
PATIENT = {"exam_id": int(EXAM_ID),
           "patient_id": int(row["patient_id"]),
           "age": int(row["age"]),
           "sex": "male" if row["is_male"] else "female"}
print("Recording", PATIENT["exam_id"], "| patient", PATIENT["patient_id"],
      "| age", PATIENT["age"], "|", PATIENT["sex"])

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

# ---------- what is inside the 36 dots ----------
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


# ---------- 6. put everything in a NetworkX graph ----------
G = nx.Graph(**PATIENT)                           # one graph = one recording of one patient
for number, node in enumerate(nodes):
    G.add_node(number, **node)                   # ** saves all the dot's information
G.add_edges_from(links_along_lead, kind="lead")
G.add_edges_from(links_between_leads, kind="between_leads")
G.add_edges_from(links_between_beats, kind="next_beat")
print("NetworkX graph:", G.number_of_nodes(), "nodes,", G.number_of_edges(), "edges")
print("Neighbors of the first dot:", G.degree(0))

# ---------- save the graph as a file for Gephi ----------
H = nx.Graph()                                    # a copy with only simple information
start_place = nx.spring_layout(G, seed=1)         # starting positions for the dots
rgb = {"P": (0, 128, 0), "QRS": (255, 0, 0), "T": (128, 0, 128)}
for n, d in G.nodes(data=True):
    red, green, blue = rgb[d["wave"]]
    x, y = start_place[n]
    H.add_node(int(n), label=d["wave"] + " " + d["lead"] + " b" + str(d["beat"] + 1),
               wave=d["wave"], lead=d["lead"], beat=int(d["beat"] + 1),
               gap=round(float(d["gap"]), 2),
               **PATIENT,                       # repeated on each dot, so the file keeps it
               shape=",".join(str(round(float(v), 3)) for v in d["shape"]),
               viz={"color": {"r": red, "g": green, "b": blue, "a": 1.0},
                    "position": {"x": float(x) * 1000, "y": float(y) * 1000, "z": 0.0},
                    "size": 10.0})
relation = {"lead": "next wave", "between_leads": "other lead", "next_beat": "next beat"}
for a, b, kind in G.edges(data="kind"):
    H.add_edge(int(a), int(b), label=relation[kind], relation=relation[kind])
nx.write_gexf(H, "results/figures/ecg_graph.gexf")
print("Saved results/figures/ecg_graph.gexf")

# ---------- interactive network graph (open the .html file in a browser) ----------
def save_network(beats_shown, leads_shown, file_name, show_labels):
    net = Network(height="750px", width="100%", cdn_resources="in_line")
    wanted = [n for n in G.nodes if G.nodes[n]["beat"] < beats_shown
              and G.nodes[n]["lead"] in leads_shown]
    for n in wanted:
        d = G.nodes[n]
        name = d["wave"] + " " + d["lead"] + " b" + str(d["beat"] + 1)
        net.add_node(int(n), label=name if show_labels else " ",
                     title=name, color=COLORS[d["wave"]],   # title = text on mouse hover
                     size=18 if show_labels else 8)
    link_names = {"lead": "next wave", "between_leads": "other lead",
                  "next_beat": "next beat"}
    link_colors = {"lead": "black", "between_leads": "orange", "next_beat": "blue"}
    for a, b, kind in G.subgraph(wanted).edges(data="kind"):
        net.add_edge(int(a), int(b), color=link_colors[kind], title=link_names[kind],
                     label=link_names[kind] if show_labels else " ")
    # how strongly the dots push each other away
    net.barnes_hut(gravity=-6000, spring_length=160 if show_labels else 60)
    net.write_html("results/figures/" + file_name)
    print("Saved results/figures/" + file_name)


save_network(2, ["DII", "V1", "V6"], "network_zoom.html", show_labels=True)
save_network(len(beats), LEADS, "network_full.html", show_labels=False)

# ---------- picture 1: one beat, in rows (leads) and columns (waves) ----------
one_beat = G.subgraph([n for n in G.nodes if G.nodes[n]["beat"] == first])
place = {}
for n in one_beat.nodes:
    column = WAVES.index(G.nodes[n]["wave"])
    row = LEADS.index(G.nodes[n]["lead"])
    place[n] = (column * 4, -row)

plt.figure(figsize=(11, 12))
nx.draw_networkx_nodes(one_beat, place, node_size=500,
                       node_color=[COLORS[G.nodes[n]["wave"]] for n in one_beat.nodes])
nx.draw_networkx_labels(one_beat, place, font_size=8, font_color="white",
                        labels={n: G.nodes[n]["lead"] for n in one_beat.nodes})
along = [(a, b) for a, b, kind in one_beat.edges(data="kind") if kind == "lead"]
between = [(a, b) for a, b, kind in one_beat.edges(data="kind") if kind == "between_leads"]
nx.draw_networkx_edges(one_beat, place, edgelist=along)
nx.draw_networkx_edges(one_beat, place, edgelist=between, edge_color="orange",
                       alpha=0.35, arrows=True, arrowstyle="-",
                       connectionstyle="arc3,rad=0.3", node_size=500)
plt.title("One beat (columns: P, QRS, T)")
plt.axis("off")
plt.savefig("results/figures/nx_one_beat.png", dpi=110)

# ---------- picture 2: three beats side by side, easy to read ----------
shown = G.subgraph([n for n in G.nodes if G.nodes[n]["beat"] < 3])
place = {}
for n in shown.nodes:
    column = WAVES.index(G.nodes[n]["wave"])
    row = LEADS.index(G.nodes[n]["lead"])
    place[n] = (G.nodes[n]["beat"] * 4 + column, -row)     # left to right = time

plt.figure(figsize=(16, 10))
along = [(a, b) for a, b, kind in shown.edges(data="kind") if kind == "lead"]
next_beat = [(a, b) for a, b, kind in shown.edges(data="kind") if kind == "next_beat"]
# between leads: all 12 are linked to each other. Drawing every link would hide
# the picture, so we draw one orange line down each column instead.
nx.draw_networkx_edges(shown, place, edgelist=next_beat, edge_color="blue",
                       alpha=0.35, arrows=True, arrowstyle="-",
                       connectionstyle="arc3,rad=-0.12", node_size=420)
for x in sorted(set(x for x, y in place.values())):
    plt.plot([x, x], [0, -11], color="orange", linewidth=3, alpha=0.5, zorder=0)
nx.draw_networkx_edges(shown, place, edgelist=along, width=1.5)
nx.draw_networkx_nodes(shown, place, node_size=420,
                       node_color=[COLORS[G.nodes[n]["wave"]] for n in shown.nodes])
nx.draw_networkx_labels(shown, place, font_size=7, font_color="white",
                        labels={n: G.nodes[n]["lead"] for n in shown.nodes})
for beat in range(3):
    plt.text(beat * 4 + 1, 1.3, "BEAT " + str(beat + 1), ha="center", fontsize=14)
    for column, wave in enumerate(WAVES):
        plt.text(beat * 4 + column, 0.6, wave, ha="center", fontsize=12,
                 color=COLORS[wave])
plt.ylim(-12, 2)
plt.title("First 3 beats. black = same lead | orange = all leads linked together | "
          "blue = next beat")
plt.axis("off")
plt.tight_layout()
plt.savefig("results/figures/nx_three_beats.png", dpi=130)
plt.show()

# ---------- picture 3: zoom with node names and relation types ----------
# only 2 leads and 2 beats, so that every name and every link stays readable
small = G.subgraph([n for n in G.nodes if G.nodes[n]["beat"] < 2
                    and G.nodes[n]["lead"] in ["DII", "V1"]])
place = {}
for n in small.nodes:
    x = G.nodes[n]["beat"] * 8 + WAVES.index(G.nodes[n]["wave"]) * 2.5
    y = 2 if G.nodes[n]["lead"] == "DII" else -2
    place[n] = (x, y)

plt.figure(figsize=(16, 9))
link_colors = {"lead": "black", "between_leads": "darkorange", "next_beat": "blue"}
link_names = {"lead": "next wave", "between_leads": "other lead", "next_beat": "next beat"}
t = np.linspace(0, 1, 100)
for a, b, kind in small.edges(data="kind"):
    (x1, y1), (x2, y2) = sorted([place[a], place[b]])
    height = 0                                   # 0 = straight line
    if kind == "next_beat":                      # curve above DII, below V1
        column = WAVES.index(G.nodes[a]["wave"])
        height = (0.8 + 0.6 * column) * (1 if y1 > 0 else -1)
    x = x1 + (x2 - x1) * t
    y = y1 + (y2 - y1) * t + height * 4 * t * (1 - t)
    plt.plot(x, y, color=link_colors[kind], linewidth=1.5, zorder=1)
    # write the relation type on the middle of the link
    plt.text(x[50], y[50], link_names[kind], color=link_colors[kind], fontsize=9,
             ha="center", va="center", zorder=2,
             bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})

nx.draw_networkx_nodes(small, place, node_size=2200,
                       node_color=[COLORS[G.nodes[n]["wave"]] for n in small.nodes])
nx.draw_networkx_labels(small, place, font_size=10, font_color="white", font_weight="bold",
                        labels={n: G.nodes[n]["wave"] + "\n" + G.nodes[n]["lead"]
                                for n in small.nodes})
plt.text(2.5, 4.8, "BEAT 1", ha="center", fontsize=14)
plt.text(10.5, 4.8, "BEAT 2", ha="center", fontsize=14)
plt.ylim(-4.8, 5.4)
plt.title("Zoom: node = wave + lead, link = type of relation (2 leads, 2 beats)")
plt.axis("off")
plt.tight_layout()
plt.savefig("results/figures/nx_relations.png", dpi=130)
plt.show()