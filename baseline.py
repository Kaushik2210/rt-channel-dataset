"""Check the dataset is learnable:  python baseline.py data/munich

Two tasks on unseen map blocks, each compared with a guess that ignores H:
  line of sight or not   (vs always answering the commoner class)
  receiver position      (vs always answering the average training position)
"""
import argparse

import torch
from torch import nn

from chandata.torch_data import ChannelDataset


def delay_domain(x):
    """(N, 2, ant, sc) frequency response -> same shape in the delay domain.

    Paths show up as separate peaks there, which a small CNN reads far more
    easily than phase ramps across subcarriers.
    """
    h = torch.fft.ifft(torch.complex(x[:, 0], x[:, 1]), dim=-1, norm="ortho")
    return torch.stack([h.real, h.imag, h.abs()], dim=1)


def remove_timing(x, first_delay_ns, scs_hz):
    """Shift every channel so its first path arrives at delay zero.

    The stored H keeps the true time of flight, which a real receiver only
    knows if its clock is synchronised to the base station.
    """
    n_sc = x.shape[-1]
    f = (torch.arange(n_sc) - n_sc // 2) * scs_hz
    angle = 2 * torch.pi * f[None, :] * (first_delay_ns[:, None] * 1e-9)
    h = torch.complex(x[:, 0], x[:, 1]) * torch.polar(torch.ones_like(angle), angle)[:, None, :]
    return torch.stack([h.real, h.imag], dim=1).to(x.dtype)


class SmallCNN(nn.Module):
    def __init__(self, n_out):
        super().__init__()
        layers, ch = [], 3
        for out in (16, 32, 64):
            layers += [nn.Conv2d(ch, out, (3, 7), padding=(1, 3)), nn.ReLU(), nn.MaxPool2d((1, 4))]
            ch = out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.LazyLinear(128), nn.ReLU(), nn.Linear(128, n_out))

    def forward(self, x):
        return self.head(self.features(x))


def fit(x_train, y_train, x_val, y_val, n_out, loss_fn, epochs):
    """Train and return the model from the epoch with the lowest val loss."""
    model = SmallCNN(n_out)
    model(x_train[:2])  # create the lazy layer before building the optimiser
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, best_state = float("inf"), None
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(x_train)).split(64):
            opt.zero_grad()
            loss_fn(model(x_train[idx]), y_train[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(x_val), y_val).item()
        if val < best:
            best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def run(root, epochs=20, seed=0, timing=True):
    torch.manual_seed(seed)
    data = {s: ChannelDataset(root, s) for s in ("train", "val", "test")}
    if not timing:
        for d in data.values():
            d.x = remove_timing(d.x, d.labels["first_delay_ns"], d.manifest["meta"]["scs_hz"])
    x = {s: delay_domain(d.x) for s, d in data.items()}

    los = {s: d.labels["los"].long() for s, d in data.items()}
    model = fit(x["train"], los["train"], x["val"], los["val"], 2, nn.CrossEntropyLoss(), epochs)
    with torch.no_grad():
        accuracy = (model(x["test"]).argmax(1) == los["test"]).float().mean().item()
    common = int(los["train"].float().mean().item() > 0.5)
    guess_accuracy = (los["test"] == common).float().mean().item()

    pos = {s: d.labels["position"][:, :2] for s, d in data.items()}
    mean, std = pos["train"].mean(0), pos["train"].std(0)
    norm = {s: (p - mean) / std for s, p in pos.items()}
    model = fit(x["train"], norm["train"], x["val"], norm["val"], 2, nn.MSELoss(), epochs)
    with torch.no_grad():
        predicted = model(x["test"]) * std + mean
    error = (predicted - pos["test"]).norm(dim=1).median().item()
    guess_error = (mean - pos["test"]).norm(dim=1).median().item()

    return {"n_train": len(data["train"]), "n_test": len(data["test"]),
            "los_accuracy": accuracy, "los_guess_accuracy": guess_accuracy,
            "position_median_m": error, "position_guess_median_m": guess_error}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--no-timing", action="store_true", help="hide the time of flight from the model")
    a = ap.parse_args()
    r = run(a.root, a.epochs, timing=not a.no_timing)
    print(f"train {r['n_train']}, test {r['n_test']} samples")
    print(f"line of sight accuracy: {r['los_accuracy']:.1%} (guess: {r['los_guess_accuracy']:.1%})")
    print(f"median position error:  {r['position_median_m']:.1f} m (guess: {r['position_guess_median_m']:.1f} m)")
