import numpy as np
import torch
from torch import nn


def block(channels_in, channels_out):
    """One CNN block: look for shapes, tidy the numbers, keep the positive, shrink."""
    return nn.Sequential(
        nn.Conv1d(channels_in, channels_out, kernel_size=15, padding=7),  # sliding filters
        nn.BatchNorm1d(channels_out),       # keeps the numbers in a stable range
        nn.ReLU(),                          # negative answers become 0
        nn.MaxPool1d(4),                    # keep the strongest of every 4 moments
    )


class ECGNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = block(12, 32)         # input: the 12 leads
        self.block2 = block(32, 64)
        self.block3 = block(64, 128)
        self.block4 = block(128, 128)
        self.block5 = block(128, 128)
        self.answer = nn.Linear(128, 6)     # 6 scores, one per problem

    def forward(self, x, show=False):
        x = self.block1(x)
        if show: print("after block 1:", tuple(x.shape))
        x = self.block2(x)
        if show: print("after block 2:", tuple(x.shape))
        x = self.block3(x)
        if show: print("after block 3:", tuple(x.shape))
        x = self.block4(x)
        if show: print("after block 4:", tuple(x.shape))
        x = self.block5(x)
        if show: print("after block 5:", tuple(x.shape))
        x = x.mean(dim=2)                   # average over time: a summary of 128 numbers
        if show: print("summary      :", tuple(x.shape))
        x = self.answer(x)
        if show: print("6 scores     :", tuple(x.shape))
        return x


def scale_age_sex(age, male):
    """Age and sex as 2 numbers of similar size. Fixed rule, nothing is learned from the data:
    50 years -> 0, 70 years -> 1, 30 years -> -1; woman -> 0, man -> 1."""
    return torch.stack([(age - 50) / 20, male], dim=1).float()


class ECGNetAgeSex(ECGNet):
    """The same CNN. Only the last step changes: it also sees age and sex."""

    def __init__(self):
        super().__init__()                       # all the blocks of ECGNet
        self.answer = nn.Linear(128 + 2, 6)      # 128 ECG numbers + age + sex -> 6 scores

    def forward(self, x, age_sex):
        for one_block in [self.block1, self.block2, self.block3, self.block4, self.block5]:
            x = one_block(x)
        summary = x.mean(dim=2)                  # the same 128-number summary of the ECG
        return self.answer(torch.cat([summary, age_sex], dim=1))


if __name__ == "__main__":                  # runs only when you start this file
    device = "cuda" if torch.cuda.is_available() else "cpu"
    signals = np.load("data/processed/part0_signals.npy", mmap_mode="r")
    batch = torch.tensor(np.array(signals[:4]), dtype=torch.float32).to(device)  # 4 ECGs

    model = ECGNet().to(device)
    print("device       :", device)
    print("input        :", tuple(batch.shape))
    scores = model(batch, show=True)
    print("numbers to learn:", sum(p.numel() for p in model.parameters()))
    print("\nProbabilities for the first ECG (model NOT trained yet):")
    print(torch.sigmoid(scores[0]).detach().cpu().numpy().round(2))