import h5py
import neurokit2 as nk
import numpy as np
import pandas as pd
import torch

LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
WAVES = ["P", "QRS", "T"]                     # 0, 1, 2
RELATIONS = ["next wave", "other lead", "next beat"]   # 0, 1, 2


def find_beats(ecg):
    """Return the P, QRS and T boxes of every complete beat (same rules as before)."""
    padded = np.pad(ecg[:, 1], 400, mode="reflect")            # lead DII
    _, info = nk.ecg_peaks(padded, sampling_rate=400)
    peaks = np.array(info["ECG_R_Peaks"]) - 400
    peaks = peaks[(peaks >= 0) & (peaks < len(ecg))]
    if len(peaks) < 2:
        return []
    gaps = np.diff(peaks) / 400                                # seconds between beats
    beats = []
    for i, r in enumerate(peaks):
        before = gaps[i - 1] if i > 0 else np.median(gaps)
        after = gaps[i] if i < len(gaps) else np.median(gaps)
        boxes = [(r - int(min(0.40, 0.45 * before) * 400), r - 36),       # P
                 (r - 32, r + 44),                                        # QRS
                 (r + 48, r + int(min(0.42, 0.55 * after) * 400))]        # T
        if (boxes[0][0] >= 0 and boxes[2][1] <= len(ecg)
                and all(end - start >= 2 for start, end in boxes)):
            beats.append((boxes, before))
    return beats


def make_links(number_of_beats):
    """The links depend only on how many beats there are, not on the signal."""
    def dot(beat, lead, wave):                # the number of one dot
        return beat * 36 + lead * 3 + wave

    links = []                                # (from, to, relation)
    for b in range(number_of_beats):
        for lead in range(12):                # P - QRS - T in one lead
            links += [(dot(b, lead, 0), dot(b, lead, 1), 0),
                      (dot(b, lead, 1), dot(b, lead, 2), 0)]
        for wave in range(3):                 # same wave, every pair of leads
            for i in range(12):
                for j in range(i + 1, 12):
                    links.append((dot(b, i, wave), dot(b, j, wave), 1))
        if b + 1 < number_of_beats:           # same dot, next beat
            for lead in range(12):
                for wave in range(3):
                    links.append((dot(b, lead, wave), dot(b + 1, lead, wave), 2))
    links += [(to, start, kind) for start, to, kind in links]   # messages go both ways
    links = torch.tensor(links).t()
    return links[:2].contiguous(), links[2].clone()


def make_graph(ecg, beats, link_store):
    """Turn one ECG (moments x 12 leads) into one graph."""
    shapes, waves, leads, gaps = [], [], [], []
    for boxes, gap in beats:
        for lead in range(12):
            for wave in range(3):
                start, end = boxes[wave]
                piece = ecg[start:end, lead]
                shapes.append(np.interp(np.linspace(0, 1, 64),
                                        np.linspace(0, 1, len(piece)), piece))
                waves.append(wave)
                leads.append(lead)
                gaps.append(gap)
    if len(beats) not in link_store:          # build the links once, then reuse them
        link_store[len(beats)] = make_links(len(beats))
    edge_index, edge_type = link_store[len(beats)]
    return dict(x=torch.from_numpy(np.array(shapes, dtype="float16")),
                wave=torch.tensor(waves), lead=torch.tensor(leads),
                gap=torch.tensor(gaps, dtype=torch.float32),
                edge_index=edge_index, edge_type=edge_type)


def main():
    # the same recordings, in the same order, as the CNN
    signals = np.load("data/processed/part0_signals.npy", mmap_mode="r")
    answers = np.load("data/processed/part0_labels.npy")
    split = np.load("data/processed/part0_split.npy")
    exams = pd.read_csv("data/raw/exams.csv").set_index("exam_id")
    with h5py.File("data/raw/exams_part0.hdf5", "r") as file:
        ids = [int(i) for i in file["exam_id"][:] if int(i) in exams.index]
    assert len(ids) == len(signals), "run prepare_cnn.py again"
    assert np.array_equal(exams.loc[ids, LABELS].to_numpy().astype("float32"), answers)

    graphs, skipped, link_store = [], [], {}
    for row, exam_id in enumerate(ids):
        ecg = np.array(signals[row], dtype="float64").T        # moments x 12 leads
        real = np.where(np.any(ecg != 0, axis=1))[0]           # without the zero padding
        ecg = ecg[real[0]:real[-1] + 1] if len(real) else ecg[:0]
        try:
            beats = find_beats(ecg) if len(ecg) > 800 else []
        except Exception as error:                             # report it, do not hide it
            print("  beat search failed for exam", exam_id, "-", error)
            beats = []
        if not beats:
            skipped.append((row, exam_id, split[row]))
            continue
        graph = make_graph(ecg, beats, link_store)
        info = exams.loc[exam_id]
        graph["y"] = torch.from_numpy(answers[row:row + 1].copy())
        graph["age"] = torch.tensor([float(info["age"])])
        graph["male"] = torch.tensor([float(info["is_male"])])
        graph["patient_id"] = int(info["patient_id"])
        graph["exam_id"] = exam_id
        graph["row"] = row                                        # same row as in the CNN files
        graph["split"] = str(split[row])
        graphs.append(graph)
        if row % 2000 == 0:
            print("  done", row)

    torch.save(graphs, "data/processed/part0_graphs.pt")
    pd.DataFrame(skipped, columns=["row", "exam_id", "split"]).to_csv(
        "data/processed/part0_skipped.csv", index=False)

    # check what we made
    beats_per_graph = [len(g["x"]) // 36 for g in graphs]
    print("\nGraphs made:", len(graphs), "| skipped (no complete beat):", len(skipped))
    print("Beats per graph: smallest", min(beats_per_graph),
          "| middle", int(np.median(beats_per_graph)), "| largest", max(beats_per_graph))
    print("One graph (exam", graphs[0]["exam_id"], "): dots", tuple(graphs[0]["x"].shape),
          "| links", graphs[0]["edge_index"].shape[1], "(both directions)")
    table = pd.DataFrame(torch.cat([g["y"] for g in graphs]).numpy(), columns=LABELS)
    table["split"] = [g["split"] for g in graphs]
    print("\nGraphs per group:")
    print(table["split"].value_counts().to_string())
    print("\nGraphs with each problem:")
    print(table.groupby("split")[LABELS].sum().astype(int).to_string())


if __name__ == "__main__":
    main()