"""Causal residual expert on the four most recent available states."""

import numpy as np
import torch
from torch import nn


def sequence(bank):
    frame = bank["frame"]
    values = np.column_stack([bank["picked_X"], bank["picked_P"]])
    n, dim = values.shape
    x = np.zeros((n, 4, dim + 1), np.float32)
    for _, task in frame.groupby(["subject", "seed", "task"], sort=False):
        order = task.sort_values(["clock", "endpoint_id", "probe"], kind="stable")
        past = []
        # Same-clock rows cannot see one another.
        for _, group in order.groupby("clock", sort=False):
            for i in group.index:
                rows = past + [i]
                x[i, -len(rows) :, :dim] = values[rows]
                x[i, -len(rows) :, dim] = 1
            past = (past + list(group.index))[-3:]
    return x


def normalize(x, mu, sd):
    x[:, :, :-1] = np.clip((x[:, :, :-1] - mu) / sd, -8, 8) * x[:, :, -1:]
    return x


class TCN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv1d(dim, 16, 1)
        self.blocks = nn.ModuleList(
            [nn.Conv1d(16, 16, 3, dilation=d, padding=2 * d) for d in (1, 2, 4)]
        )
        self.drop = nn.Dropout(0.0)
        self.head = nn.Linear(16, 1)

    def forward(self, x):
        z = self.proj(x.transpose(1, 2))
        for block in self.blocks:
            z = z + self.drop(torch.relu(block(z)[..., : x.shape[1]]))
        return self.head(z[:, :, -1]).squeeze(-1)


def train(bank, weights, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20260817)
    if device == "cuda":
        torch.cuda.manual_seed_all(20260817)

    x = sequence(bank)
    valid = x[:, :, :-1][x[:, :, -1].astype(bool)]
    mu, sd = valid.mean(0), np.maximum(valid.std(0), 1e-4)
    x = normalize(x, mu, sd)
    y = bank["frame"].target.to_numpy() - bank["anchor"]
    net = TCN(x.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    x, y, w = [
        torch.as_tensor(v, dtype=torch.float32, device=device)
        for v in (x, y, weights / weights.sum())
    ]

    def loss(i):
        batch = slice(i, i + 256)
        return (w[batch] * abs(net(x[batch]) - y[batch])).sum()

    best, wait, state = np.inf, 0, None
    batches = range(0, len(x), 256)
    for epoch in range(60):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        for i in batches:
            loss(i).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        net.eval()
        with torch.no_grad():
            score = sum(float(loss(i).cpu()) for i in batches)
        if score < best - 1e-5:
            best, wait = score, 0
            state = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
        else:
            wait += 1
        if epoch >= 14 and wait >= 10:
            break
    if state is None:
        raise FloatingPointError("No finite TCN training loss")
    return dict(state=state, mu=mu, sd=sd)


def predict(model, bank):
    torch.set_num_threads(1)
    x = normalize(sequence(bank), model["mu"], model["sd"])
    net = TCN(x.shape[-1])
    net.load_state_dict({k: torch.as_tensor(v) for k, v in model["state"].items()})
    net.eval()
    with torch.no_grad():
        out = [net(torch.as_tensor(x[i : i + 256])).numpy() for i in range(0, len(x), 256)]
    return bank["anchor"] + np.clip(np.concatenate(out).astype(float), -2, 2)
