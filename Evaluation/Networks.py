"""Physiological encoders for the three full-sensing neural comparators."""

import copy
import math

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F


class FatigueNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.proj = nn.Linear(1, 32)
        self.types = nn.Parameter(torch.zeros(1, n, 32))
        nn.init.normal_(self.types, std=0.02)
        self.q = nn.Linear(32, 1, bias=False)
        self.k = nn.Linear(32, 1, bias=False)
        self.layer = nn.TransformerEncoderLayer(
            32, 4, dim_feedforward=64, dropout=0.1, batch_first=True
        )
        self.head = nn.Linear(32, 1)

    def embed(self, x):
        h = self.proj(x) + self.types
        score = F.leaky_relu(self.q(h) + self.k(h).transpose(1, 2), 0.2)
        h = torch.bmm(torch.softmax(score, dim=-1), h)
        return self.layer(h).mean(1)

    def forward(self, x):
        return self.head(self.embed(x)).squeeze(-1)


def fatigue_net(x, y, v, groups, seed):
    """Each modality is a node with the mean of its standardized features."""

    def nodes(values):
        z = np.stack([values[:, g].mean(1) for g in groups], axis=1)
        return torch.from_numpy(z.astype("float32")[:, :, None])

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = FatigueNet(len(groups))
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.001)
    xx = nodes(x)
    yy = torch.tensor((y - float(y.mean())) / max(float(y.std()), 1e-8), dtype=torch.float32)
    for epoch in range(40):
        model.train()
        opt.zero_grad()
        loss = torch.mean((model(xx) - yy) ** 2)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite graph loss.")
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        val = np.column_stack([v, model.embed(nodes(v)).numpy()])
        train = np.column_stack([x, model.embed(nodes(x)).numpy()])
    return train, val


class Autoencoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        h, z = math.ceil(d / 2), math.ceil(d / 4)
        self.encoder = nn.Sequential(
            nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, z), nn.LayerNorm(z)
        )
        self.decoder = nn.Sequential(nn.Linear(z, h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def embed(model, x):
    model.eval()
    with torch.no_grad():
        return model.encoder(torch.tensor(x, dtype=torch.float32)).numpy()


def reconstruct(train, test, spec, seed):
    """Task-local test-time adaptation uses sEMG reconstruction only."""
    fields = spec["features"]
    columns = [k for k in fields["E"] if k not in fields["C"]]
    scaler = StandardScaler()
    x, v = scaler.fit_transform(train[columns]), scaler.transform(test[columns])
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    initial = Autoencoder(x.shape[1])
    opt = torch.optim.Adam(initial.parameters(), lr=0.001)
    data = torch.tensor(x, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(40):
        for ids in torch.randperm(len(data), generator=gen).split(64):
            opt.zero_grad()
            loss = F.mse_loss(initial(data[ids]), data[ids])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite reconstruction loss.")
            loss.backward()
            opt.step()
    z = embed(initial, x)
    result = np.full((len(test), z.shape[1]), np.nan)
    positions = {idx: i for i, idx in enumerate(test.index)}
    for _, task in test.groupby(["subject", spec["task"]], sort=True):
        model = copy.deepcopy(initial)
        model.decoder.requires_grad_(False)
        opt = torch.optim.SGD(model.encoder.parameters(), lr=1e-4)
        ordered = task.sort_values([spec["clock"], "row_id"])
        # Simultaneous windows share one reconstruction update.
        for _, block in ordered.groupby(spec["clock"], sort=True):
            ids = [positions[i] for i in block.index]
            batch = torch.tensor(v[ids], dtype=torch.float32)
            for step in range(3):
                opt.zero_grad()
                loss = F.mse_loss(model(batch), batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite adaptation loss.")
                loss.backward()
                opt.step()
            result[ids] = embed(model, v[ids])
    return z, result


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -0.1 * grad


class DANN(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.task = nn.Linear(128, 1)
        self.domain = nn.Linear(128, n)

    def forward(self, x):
        z = self.encoder(x)
        return z, self.task(z).squeeze(1), self.domain(Reverse.apply(z))


def contrastive(z, y):
    z = F.normalize(z, dim=1)
    score = z @ z.T / 0.07
    eye = torch.eye(len(y), dtype=torch.bool)
    score = score.masked_fill(eye, float("-inf"))
    positive = (torch.abs(y[:, None] - y[None, :]) <= 1) & ~eye
    valid = positive.sum(1) > 0
    if not bool(valid.any()):
        return z.sum() * 0
    logp = score - torch.logsumexp(score, dim=1, keepdim=True)
    return -(logp.masked_fill(~positive, 0).sum(1)[valid] / positive.sum(1)[valid]).mean()


def train_dann(x, y, subjects, epochs, seed, validation=None):
    torch.manual_seed(seed)
    codes, labels = pd.factorize(subjects, sort=True)
    model = DANN(x.shape[1], len(labels))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    xx = torch.tensor(x, dtype=torch.float32)
    yy = torch.tensor(y, dtype=torch.float32)
    domain = torch.tensor(codes, dtype=torch.long)
    states, scores = [], []
    if validation is not None:
        from Evaluation.Baselines import participant_mae

        v, target, groups = validation
        vv = torch.tensor(v, dtype=torch.float32)
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(y)).split(64):
            opt.zero_grad()
            z, pred, logits = model(xx[ids])
            task = torch.mean((pred - yy[ids]) ** 2)
            supcon = contrastive(z, yy[ids]) if len(ids) > 1 else z.sum() * 0
            loss = task + 0.5 * supcon + F.cross_entropy(logits, domain[ids])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite domain loss.")
            loss.backward()
            opt.step()
        model.eval()
        if validation is not None:
            states.append(copy.deepcopy(model.state_dict()))
            with torch.no_grad():
                pred = model.task(model.encoder(vv)).squeeze(1).numpy()
            scores.append(participant_mae(target, pred, groups))
    return model, states, scores


def adversarial(data, spec, folds, train, test, seed):
    from Evaluation.Baselines import select

    torch.set_num_threads(1)
    fields = spec["features"]
    cols = list(dict.fromkeys(k for arm in "EI" for k in fields[arm] if k not in fields["C"]))
    y = data[spec["target"]].to_numpy(float)
    groups = data.subject.to_numpy()
    x = data.iloc[train][cols].to_numpy(float)
    test_x = data.iloc[test][cols].to_numpy(float)
    packs, scores = [], []
    for a, b in folds:
        scaler = StandardScaler().fit(x[np.searchsorted(train, a)])
        xx = scaler.transform(x[np.searchsorted(train, a)])
        v = scaler.transform(x[np.searchsorted(train, b)])
        model, states, losses = train_dann(xx, y[a], groups[a], 40, seed, (v, y[b], groups[b]))
        scores.append(losses)
        packs.append((xx, v, model, states))
    best = select(np.mean(scores, axis=0))
    inner = []
    for xx, v, model, states in packs:
        model.load_state_dict(states[best])
        inner.append((embed(model, xx), embed(model, v)))
    scaler = StandardScaler().fit(x)
    xx, v = scaler.transform(x), scaler.transform(test_x)
    model, _, _ = train_dann(xx, y[train], groups[train], best + 1, seed)
    return inner, (embed(model, xx), embed(model, v))
