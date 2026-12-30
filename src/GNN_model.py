import torch
from torch import nn

SIZE = 64          # how many numbers describe one dot inside the model
ROUNDS = 3         # how many times the dots listen to their neighbors


def join(graphs, device):
    """Put several graphs side by side, as one big graph with no links between them."""
    x, links, owner, start = [], [], [], 0
    for number, g in enumerate(graphs):
        # what one dot knows: its signal, which wave, which lead, time since last beat
        wave = nn.functional.one_hot(g["wave"], 3).float()         # 3 numbers
        lead = nn.functional.one_hot(g["lead"], 12).float()        # 12 numbers
        gap = g["gap"].unsqueeze(1)                                # 1 number
        x.append(torch.cat([g["x"].float(), wave, lead, gap], dim=1))   # 64+3+12+1 = 80
        links.append(g["edge_index"] + start)                      # renumber the dots
        owner.append(torch.full((len(g["x"]),), number))           # which ECG each dot is from
        start += len(g["x"])
    return (torch.cat(x).to(device), torch.cat(links, dim=1).to(device),
            torch.cat(owner).to(device))


def link_types(graphs, device):
    """The type of every link, in the same order as join(): 0 next wave, 1 other lead, 2 next beat."""
    return torch.cat([g["edge_type"] for g in graphs]).to(device)


def average(values, group, how_many, weights=None):
    """Average the rows of `values` that have the same group number.
    With weights, each row counts as much as its weight (a weight of 0 = the row is ignored).
    The division is never by less than 1, so if almost every link is silent the message fades."""
    if weights is None:
        weights = values.new_ones(len(values))
    total = values.new_zeros(how_many, values.shape[1]).index_add_(0, group, values * weights.unsqueeze(1))
    count = values.new_zeros(how_many).index_add_(0, group, weights)
    return total / count.clamp(min=1).unsqueeze(1)


class Round(nn.Module):
    """One round: every dot listens to its neighbors, then updates itself."""

    def __init__(self):
        super().__init__()
        self.own = nn.Linear(SIZE, SIZE)          # what I already know
        self.heard = nn.Linear(SIZE, SIZE)        # what my neighbors told me
        self.norm = nn.LayerNorm(SIZE)            # keeps the numbers in a stable range

    def forward(self, h, links, weights=None):
        sender, receiver = links
        # weights are used only to explain: a link with weight 0 is silent, and the dot
        # averages over the links that are still active
        message = average(h[sender], receiver, len(h), weights)    # step 1: collect
        new = torch.relu(self.norm(self.own(h) + self.heard(message)))   # step 2: update
        return h + new                            # keep the old knowledge and add the new


class TypedRound(nn.Module):
    """One round where every dot listens to each TYPE of neighbor separately."""

    def __init__(self):
        super().__init__()
        self.own = nn.Linear(SIZE, SIZE)
        self.heard = nn.ModuleList([nn.Linear(SIZE, SIZE) for _ in range(3)])   # one per link type
        self.norm = nn.LayerNorm(SIZE)

    def forward(self, h, links, types):
        sender, receiver = links
        total = self.own(h)
        for kind in range(3):                     # next wave, other lead, next beat
            chosen = types == kind
            message = average(h[sender[chosen]], receiver[chosen], len(h))   # 11 other leads count as one voice
            total = total + self.heard[kind](message)
        return h + torch.relu(self.norm(total))


class ECGGraphNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Sequential(nn.Linear(80, SIZE), nn.ReLU())
        self.rounds = nn.ModuleList([Round() for _ in range(ROUNDS)])
        self.answer = nn.Sequential(nn.Linear(2 * SIZE, SIZE), nn.ReLU(), nn.Linear(SIZE, 6))

    def summarize(self, x, links, owner, weights=None):
        """All the steps before the answer: 128 numbers per ECG.
        weights: one number per link (1 = normal, 0 = removed); used only to explain."""
        h = self.start(x)                         # every dot: 80 numbers -> 64
        for one_round in self.rounds:
            h = one_round(h, links, weights)
        return self.readout(h, owner)

    def readout(self, h, owner):
        """Summarize all the dots of one ECG: the average, and the strongest values."""
        how_many = int(owner.max()) + 1           # how many ECGs in this batch
        mean = average(h, owner, how_many)
        strongest = h.new_zeros(how_many, SIZE).scatter_reduce_(
            0, owner.unsqueeze(1).expand(-1, SIZE), h, reduce="amax", include_self=False)
        return torch.cat([mean, strongest], dim=1)

    def forward(self, x, links, owner, weights=None):
        return self.answer(self.summarize(x, links, owner, weights))   # 6 scores per ECG


class ECGGraphNetTypes(ECGGraphNet):
    """The same GNN, but the 3 kinds of link are heard separately (a relational GNN)."""

    def __init__(self):
        super().__init__()
        self.rounds = nn.ModuleList([TypedRound() for _ in range(ROUNDS)])

    def forward(self, x, links, owner, types):
        h = self.start(x)
        for one_round in self.rounds:
            h = one_round(h, links, types)
        return self.answer(self.readout(h, owner))


class ECGGraphNetAgeSex(ECGGraphNet):
    """The same GNN. Only the last step changes: it also sees age and sex."""

    def __init__(self):
        super().__init__()
        self.answer = nn.Sequential(nn.Linear(2 * SIZE + 2, SIZE), nn.ReLU(), nn.Linear(SIZE, 6))

    def forward(self, x, links, owner, age_sex):
        return self.answer(torch.cat([self.summarize(x, links, owner), age_sex], dim=1))


# a small check: run this file to see the shapes (nothing is trained here)
if __name__ == "__main__":
    graphs = torch.load("data/processed/part0_graphs.pt")[:4]
    x, links, owner = join(graphs, "cpu")
    model = ECGGraphNet()
    print("4 ECGs joined:", x.shape[0], "dots,", links.shape[1], "links")
    print("Numbers per dot:", x.shape[1])
    print("Output:", tuple(model(x, links, owner).shape), "(4 ECGs x 6 problems)")
    print("Numbers the model can learn:", sum(p.numel() for p in model.parameters()))