import torch

from GNN_model import ECGGraphNet, join, link_types

LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
TYPES = ["next wave", "other lead", "next beat"]
PROBLEM = "1dAVb"                                   # change to any of the 6 labels
HOW_MANY = 5                                     # how many ECGs to look at

# the trained GNN (seed 42), used as it is: nothing is trained here
model = ECGGraphNet()
model.load_state_dict(torch.load("models/gnn_part0_seed42.pt", map_location="cpu"))
model.eval()
graphs = torch.load("data/processed/part0_graphs.pt")
k = LABELS.index(PROBLEM)

# a typical "time since previous beat", from the TRAINING graphs only
typical_gap = torch.cat([g["gap"][::36] for g in graphs if g["split"] == "train"]).median().item()


def score(g, weights=None, no_timing=False):
    x, links, owner = join([g], "cpu")
    if no_timing:
        x[:, -1] = typical_gap                   # the last number of each dot is the timing
    with torch.no_grad():
        return torch.sigmoid(model(x, links, owner, weights))[0, k].item()


# explain only ECGs that really have the problem AND that the model gets right (score >= 0.5)
sick = [g for g in graphs if g["split"] == "validation" and g["y"][0, k] == 1]
right = [g for g in sick if score(g) >= 0.5][:HOW_MANY]
print(f"{PROBLEM}: {len(right)} validation ECGs with {PROBLEM} that the model gets right (score >= 0.5)")
print(f"Typical time between beats (training ECGs): {typical_gap:.2f} s\n")

print(f"{'exam':>9}  {'all links':>9}  " + "  ".join(f"{'no ' + t:>13}" for t in TYPES)
      + f"  {'no timing':>9}")
for g in right:
    types = link_types([g], "cpu")
    # check: weights all equal to 1 must give exactly the normal score
    assert abs(score(g, torch.ones(len(types))) - score(g)) < 1e-6
    line = f"{g['exam_id']:>9}  {score(g):9.3f}  "
    for kind in range(3):
        weights = (types != kind).float()        # 0 for the silenced kind, 1 for the others
        line += f"{score(g, weights):13.3f}  "
    line += f"{score(g, no_timing=True):9.3f}"
    print(line)