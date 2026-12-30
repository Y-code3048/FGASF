"""Modality-masked Transformer, probe utility head and acquisition gate."""

from __future__ import annotations

import copy
import os
import random
from collections.abc import Sequence
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import Tensor, nn
from torch.nn import functional as F

from Core.Model import fit_arm, matrix
from Evaluation.Baselines import SEED
from Evaluation.Predictors import split


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONFIG = dict(
    seed=SEED,
    d_model=32,
    nhead=4,
    dropout=0.1,
    epoch_candidates=[20, 40, 60, 80],
    batch_size=256,
    learning_rate=0.001,
    weight_decay=0.01,
    utility_epochs=150,
    gate_epochs=150,
    utility_loss_weight=1.0,
)


MASKS = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1], [1, 1, 1, 1]], dtype=bool)
TASKS = tuple(f"task{i}_{s}" for i, s in enumerate(("35i", "45i", "55i", "35e", "45e", "55e"), 1))
LOADS = ("30-40", "40-50", "50-60")


ACTION_NAMES = ("C", "E", "I", "P", "EIP")


MASK = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]], bool)


def semantic_groups(columns):
    names = sorted({c.split("__")[1] for c in columns})
    groups = [[i for i, c in enumerate(columns) if c.split("__")[1] == n] for n in names]
    if len({len(g) for g in groups}) != 1 or sorted(sum(groups, [])) != list(range(len(columns))):
        raise ValueError("Semantic feature groups must be equal and cover every column once.")
    return (groups, names)


class FoldPreprocessor:
    def __init__(self, features):
        self.features = features

    def fit(self, rows, forbidden_subjects=()):
        self.fit_subjects = sorted(rows.subject.unique())
        if set(self.fit_subjects) & set(forbidden_subjects):
            raise ValueError("Forbidden participant in preprocessing fit.")
        self.elapsed = StandardScaler().fit(rows[["borg_time_s"]])
        self.categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
            rows[["task_id", "load_range"]]
        )
        self.sensors = {a: StandardScaler().fit(rows[self.features[a]]) for a in ("E", "I", "P")}
        self.y_mean = float(rows.Borg.mean())
        self.y_scale = max(float(rows.Borg.std(ddof=0)), 1.0)
        return self

    def transform(self, rows):
        known_task, known_load = map(set, self.categorical.categories_)
        context = np.column_stack(
            [
                self.elapsed.transform(rows[["borg_time_s"]])[:, 0],
                *[
                    (rows.task_id.eq(t) & rows.task_id.isin(known_task)).to_numpy(float)
                    for t in TASKS
                ],
                *[
                    (rows.load_range.eq(t) & rows.load_range.isin(known_load)).to_numpy(float)
                    for t in LOADS
                ],
            ]
        )
        arrays = (
            context,
            *[self.sensors[a].transform(rows[self.features[a]]) for a in ("E", "I", "P")],
        )
        if [x.shape[1] for x in arrays] != [10, 60, 180, 6] or not all(
            (np.isfinite(x).all() for x in arrays)
        ):
            raise ValueError("Invalid feature dimensions.")
        return tuple((x.astype(np.float32) for x in arrays))


def participant_weights(subjects):
    s = np.asarray(subjects)
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inverse]
    return (w / w.mean()).astype(np.float32)


class FeatureGroupEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        groups: Sequence[Sequence[int]] | None = None,
    ) -> None:
        super().__init__()
        if input_dim < 1 or d_model < 1 or nhead < 1 or d_model % nhead:
            raise ValueError("Positive input width and d_model divisible by nhead required.")
        if num_layers != 2:
            raise ValueError("The locked FMUA feature encoder has exactly two layers.")
        selected = [[i] for i in range(input_dim)] if groups is None else [list(g) for g in groups]
        if not selected or not selected[0] or len({len(g) for g in selected}) != 1:
            raise ValueError("Feature groups must be nonempty and have equal sizes.")
        flattened = [i for group in selected for i in group]
        if any((not isinstance(i, int) for i in flattened)):
            raise TypeError("Feature-group indices must be integers.")
        if sorted(flattened) != list(range(input_dim)):
            raise ValueError("Feature groups must cover every column exactly once.")
        self.input_dim = input_dim
        self.register_buffer("group_indices", torch.tensor(selected, dtype=torch.long))
        self.projection = nn.Linear(len(selected[0]), d_model)
        self.feature_identity = nn.Parameter(torch.empty(1, len(selected), d_model))
        nn.init.normal_(self.feature_identity, mean=0.0, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        for block in self.encoder.layers:
            for parameter in block.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, values: Tensor) -> Tensor:
        grouped = values[:, self.group_indices]
        tokens = self.projection(grouped) + self.feature_identity
        return self.norm(self.encoder(tokens).mean(dim=1))


def _mlp_encoder(input_dim: int, d_model: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, d_model),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_model, d_model),
        nn.LayerNorm(d_model),
    )


class MultimodalTransformer(nn.Module):
    def __init__(
        self,
        context_dim: int = 10,
        emg_dim: int = 60,
        imu_dim: int = 180,
        pulse_dim: int = 6,
        d_model: int = 32,
        nhead: int = 4,
        dropout: float = 0.1,
        emg_groups: Sequence[Sequence[int]] | None = None,
        imu_groups: Sequence[Sequence[int]] | None = None,
    ) -> None:
        super().__init__()
        if min(context_dim, emg_dim, imu_dim, pulse_dim) < 1:
            raise ValueError("All modality widths must be positive.")
        if nhead < 1 or d_model % nhead:
            raise ValueError("d_model must be divisible by a positive nhead.")
        self.input_dims = (context_dim, emg_dim, imu_dim, pulse_dim)
        self.d_model = d_model
        self.context_encoder = _mlp_encoder(context_dim, d_model, dropout)
        self.emg_encoder = FeatureGroupEncoder(
            emg_dim, d_model, nhead, dropout=dropout, groups=emg_groups
        )
        self.imu_encoder = FeatureGroupEncoder(
            imu_dim, d_model, nhead, dropout=dropout, groups=imu_groups
        )
        self.pulse_encoder = _mlp_encoder(pulse_dim, d_model, dropout)
        self.modality_identity = nn.Parameter(torch.empty(1, 4, d_model))
        nn.init.normal_(self.modality_identity, mean=0.0, std=0.02)
        self.attention_norm = nn.LayerNorm(d_model)
        self.cross_attention = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.fusion_norm = nn.LayerNorm(d_model)
        self.fusion_ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.output_norm = nn.LayerNorm(d_model)
        self.rpe_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def forward(
        self,
        context: Tensor,
        emg: Tensor,
        imu: Tensor,
        pulse: Tensor,
        available_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        inputs = (context, emg, imu, pulse)
        if context.ndim != 2:
            raise ValueError("Inputs must be B-by-feature tensors.")
        batch_size = context.shape[0]
        for values, width in zip(inputs, self.input_dims):
            if values.ndim != 2 or values.shape != (batch_size, width):
                raise ValueError(f"Expected input shape ({batch_size}, {width}).")
            if values.device != context.device or values.dtype != context.dtype:
                raise ValueError("Modality tensors must have the same device and dtype.")
        if available_mask is None:
            available_mask = torch.ones((batch_size, 4), dtype=torch.bool, device=context.device)
        if available_mask.dtype != torch.bool or available_mask.shape != (batch_size, 4):
            raise ValueError("available_mask must be a boolean B-by-4 tensor.")
        if available_mask.device != context.device:
            raise ValueError("The availability mask must be on the input device.")
        if not bool(available_mask[:, 0].all()):
            raise ValueError("Context must always be available.")
        cleaned = [
            torch.where(available_mask[:, i, None], values, torch.zeros_like(values))
            for i, values in enumerate(inputs)
        ]
        if any((not bool(torch.isfinite(values).all()) for values in cleaned)):
            raise ValueError("Acquired features must be finite after training-fold preprocessing.")
        encoders = (self.context_encoder, self.emg_encoder, self.imu_encoder, self.pulse_encoder)
        tokens = torch.stack([encoder(x) for encoder, x in zip(encoders, cleaned)], dim=1)
        mask = available_mask.unsqueeze(-1)
        tokens = (tokens + self.modality_identity) * mask
        normalized = self.attention_norm(tokens)
        attended, attention = self.cross_attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=~available_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        fused = tokens + attended
        fused = fused + self.fusion_ffn(self.fusion_norm(fused))
        fused = fused * mask
        embedding = self.output_norm(fused.sum(dim=1) / available_mask.sum(dim=1, keepdim=True))
        attention = attention * available_mask[:, :, None] * available_mask[:, None, :]
        return {
            "prediction": self.rpe_head(embedding).squeeze(-1),
            "embedding": embedding,
            "attention": attention,
        }


class UtilityNetwork(nn.Module):
    def __init__(self, embedding_dim: int = 32, hidden_dim: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.action_names = ACTION_NAMES
        self.trunk = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.output = nn.Linear(hidden_dim, len(ACTION_NAMES))

    def forward(self, embedding: Tensor) -> Tensor:
        return self.output(self.trunk(embedding))


class AcquisitionGate(nn.Module):
    def __init__(self, embedding_dim: int = 32, hidden_dim: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.action_names = ACTION_NAMES
        self.trunk = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.action_head = nn.Linear(hidden_dim, len(ACTION_NAMES))
        self.utility_head = nn.Linear(hidden_dim, len(ACTION_NAMES))

    @classmethod
    def from_utility_network(cls, utility: UtilityNetwork) -> "AcquisitionGate":
        result = cls(utility.embedding_dim, utility.hidden_dim, utility.dropout)
        result.trunk = deepcopy(utility.trunk)
        result.utility_head = deepcopy(utility.output)
        parameter = next(utility.parameters())
        result.to(device=parameter.device, dtype=parameter.dtype)
        result.requires_grad_(True)
        result.train()
        return result

    def forward(self, embedding: Tensor) -> dict[str, Tensor]:
        hidden = self.trunk(embedding)
        logits = self.action_head(hidden)
        return {
            "logits": logits,
            "probabilities": F.softmax(logits, dim=-1),
            "utilities": self.utility_head(hidden),
        }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def model_kwargs(config, features):
    return dict(
        d_model=config["d_model"],
        nhead=config["nhead"],
        dropout=config["dropout"],
        emg_groups=semantic_groups(features["E"])[0],
        imu_groups=semantic_groups(features["I"])[0],
    )


def input_tensors(preprocessor, rows, device):
    return tuple((torch.as_tensor(x, device=device) for x in preprocessor.transform(rows)))


@torch.no_grad()
def predict_all(model, inputs, preprocessor, batch_size=256):
    model.eval()
    predictions, embedding, attention = ([], [], [])
    masks = torch.as_tensor(MASKS, device=inputs[0].device)
    for start in range(0, len(inputs[0]), batch_size):
        xb = tuple((x[start : start + batch_size] for x in inputs))
        pp = []
        for a in range(5):
            result = model(*xb, available_mask=masks[a].expand(len(xb[0]), -1))
            pp.append(
                result["prediction"].cpu().numpy() * preprocessor.y_scale + preprocessor.y_mean
            )
            if a == 4:
                embedding.append(result["embedding"].cpu().numpy())
                attention.append(result["attention"].cpu().numpy())
        predictions.append(np.column_stack(pp))
    return (np.concatenate(predictions), np.concatenate(embedding), np.concatenate(attention))


def fit_predictor(training, features, config, epochs, device, forbidden=(), validation=None):
    set_seed(config["seed"])
    pre = FoldPreprocessor(features).fit(training, forbidden)
    inputs = input_tensors(pre, training, device)
    y = torch.as_tensor(
        (training.Borg.to_numpy(np.float32) - pre.y_mean) / pre.y_scale, device=device
    )
    weight = torch.as_tensor(participant_weights(training.subject), device=device)
    masks = torch.as_tensor(MASKS, device=device)
    model = MultimodalTransformer(**model_kwargs(config, features)).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    valid_inputs = input_tensors(pre, validation, device) if validation is not None else None
    scores = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(training), device=device)
        for idx in order.split(config["batch_size"]):
            availability = masks[torch.randint(5, (len(idx),), device=device)]
            result = model(*(x[idx] for x in inputs), available_mask=availability)
            loss = ((result["prediction"] - y[idx]).square() * weight[idx]).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite predictor training loss.")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if validation is not None and epoch in config["epoch_candidates"]:
            pred, _, _ = predict_all(model, valid_inputs, pre, config["batch_size"])
            error = np.abs(pred - validation.Borg.to_numpy(float)[:, None]).mean(axis=1)
            for subject in sorted(validation.subject.unique()):
                scores.append(
                    dict(
                        epoch=epoch,
                        subject=subject,
                        MAE=float(error[validation.subject.eq(subject)].mean()),
                    )
                )
    return (model, pre, scores)


def teacher_utilities(observed, predictions):
    errors = np.abs(np.asarray(observed)[:, None] - np.asarray(predictions))
    return errors[:, :1] - errors


def teacher_actions(utilities):
    u = np.asarray(utilities)[:, 1:]
    best = u.argmax(axis=1)
    return np.where(u[np.arange(len(u)), best] > 0, best + 1, 0)


def fit_heads(embeddings, utility_targets, subjects, config, device):
    set_seed(config["seed"])
    x = torch.as_tensor(np.asarray(embeddings), dtype=torch.float32, device=device).detach()
    scale = max(float(np.std(utility_targets[:, 1:])), 0.1)
    target = torch.as_tensor(utility_targets / scale, dtype=torch.float32, device=device)
    weight = torch.as_tensor(participant_weights(subjects), device=device)
    labels = torch.as_tensor(teacher_actions(utility_targets), dtype=torch.long, device=device)
    utility = UtilityNetwork(config["d_model"]).to(device)
    opt = torch.optim.AdamW(
        utility.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    for _ in range(config["utility_epochs"]):
        utility.train()
        loss = ((utility(x) - target).square().mean(dim=1) * weight).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    utility.eval().requires_grad_(False)
    gate = AcquisitionGate.from_utility_network(utility).to(device)
    opt = torch.optim.AdamW(
        gate.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    for _ in range(config["gate_epochs"]):
        gate.train()
        result = gate(x)
        ce = nn.functional.cross_entropy(result["logits"], labels, reduction="none")
        mse = (result["utilities"] - target).square().mean(dim=1)
        loss = ((ce + config["utility_loss_weight"] * mse) * weight).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    gate.eval()
    return (utility, gate, scale)


class NeuralPreprocessor:
    def fit(self, db, tr, forbidden):
        self.fit_subjects = sorted(tr.subject.unique())
        assert not set(self.fit_subjects) & set(forbidden)
        self.forbidden = list(forbidden)
        self.dbname = db["name"]
        self.E = db["E"]
        self.I = db["I"]
        self.C = db["f"]["C"]
        _, self.ct = matrix(tr, {"dataset": db["name"]}, self.C)
        context = tr[self.C].to_numpy(float) if self.ct is None else self.ct.transform(tr)
        self.scalers = [
            StandardScaler().fit(x)
            for x in [context, tr[self.E].to_numpy(float), tr[self.I].to_numpy(float)]
        ]
        self.y_mean = float(tr[db["target"]].mean())
        self.y_scale = max(float(tr[db["target"]].std(ddof=0)), 1.0)
        return self

    def transform(self, rows):
        c = rows[self.C].to_numpy(float) if self.ct is None else self.ct.transform(rows)
        return tuple(
            (
                s.transform(x).astype(np.float32)
                for s, x in zip(
                    self.scalers, [c, rows[self.E].to_numpy(float), rows[self.I].to_numpy(float)]
                )
            )
        )


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def weights(rows):
    counts = rows.subject.value_counts()
    w = 1 / rows.subject.map(counts).to_numpy(float)
    return torch.tensor(w / w.mean(), dtype=torch.float32, device=DEVICE)


class NativeTransformer(nn.Module):
    def __init__(self, db, context_dim):
        super().__init__()
        width = 32
        self.context_encoder = _mlp_encoder(context_dim, width, 0.1)
        self.emg_encoder = FeatureGroupEncoder(len(db["E"]), width, 4, 2, 0.1, db["eg"])
        self.imu_encoder = FeatureGroupEncoder(len(db["I"]), width, 4, 2, 0.1, db["ig"])
        self.identity = nn.Parameter(torch.empty(1, 3, width))
        nn.init.normal_(self.identity, std=0.02)
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, dropout=0.1, batch_first=True)
        self.fusion_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, width)
        )
        self.output_norm = nn.LayerNorm(width)
        self.rpe_head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, c, e, i, mask):
        cleaned = [x.masked_fill(~mask[:, j, None], 0) for j, x in enumerate((c, e, i))]
        tokens = torch.stack(
            [
                enc(x)
                for enc, x in zip(
                    (self.context_encoder, self.emg_encoder, self.imu_encoder), cleaned
                )
            ],
            1,
        )
        tokens = (tokens + self.identity) * mask[:, :, None]
        norm = self.norm(tokens)
        fused = (
            tokens + self.attention(norm, norm, norm, key_padding_mask=~mask, need_weights=False)[0]
        )
        fused = fused + self.ffn(self.fusion_norm(fused))
        z = self.output_norm((fused * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True))
        return (self.rpe_head(z).squeeze(-1), z)


class NativeSiteConv(nn.Module):
    def __init__(self, groups, bn):
        super().__init__()
        self.register_buffer("indices", torch.tensor(groups, dtype=torch.long))
        parts = [nn.Conv1d(len(groups[0]), 64, 3, padding=1)]
        if bn:
            parts.append(nn.BatchNorm1d(64))
        parts.extend([nn.GELU(), nn.Dropout(0.1)])
        self.features = nn.Sequential(*parts)

    def forward(self, x):
        return self.features(x[:, self.indices].transpose(1, 2)).mean(-1)


class NativeCNN(nn.Module):
    def __init__(self, db, context_dim):
        super().__init__()
        self.emg = NativeSiteConv(db["eg"], True)
        self.imu = NativeSiteConv(db["ig"], False)
        self.projection = nn.Linear(128, 128)
        self.auxiliary = nn.Sequential(
            nn.Linear(context_dim + 128, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def forward(self, c, e, i, mask):
        branches = []
        for j, (enc, v) in enumerate([(self.emg, e), (self.imu, i)], 1):
            active = mask[:, j]
            ix = active.nonzero(as_tuple=False).flatten()
            clean = v.masked_fill(~active[:, None], 0)
            b = clean[:, :1].expand(-1, 64) * 0
            if len(ix):
                b = b.index_copy(0, ix, enc(clean[ix]))
            branches.append(b)
        z = self.projection(torch.cat(branches, 1))
        return (self.auxiliary(torch.cat([c, z], 1)).squeeze(-1), z)


def tensors(pre, rows):
    return tuple((torch.tensor(x, device=DEVICE) for x in pre.transform(rows)))


def batches(order):
    chunks = list(order.split(256))
    if len(chunks) > 1 and len(chunks[-1]) < 8:
        chunks[-2] = torch.cat(chunks[-2:])
        chunks.pop()
    return chunks


@torch.no_grad()
def predict(model, pre, rows):
    model.eval()
    xx = tensors(pre, rows)
    pp = []
    zz = []
    masks = torch.tensor(MASK, device=DEVICE)
    for a in range(4):
        if isinstance(model, NativeCNN) and a == 0:
            continue
        pred, z = model(*xx, masks[a].expand(len(rows), -1))
        pp.append(pred.cpu().numpy() * pre.y_scale + pre.y_mean)
        zz.append(z.cpu().numpy())
    return (np.stack(pp, 1), np.stack(zz, 1))


def fit(db, tr, forbidden, kind, epochs, validation=None):
    seed()
    pre = NeuralPreprocessor().fit(db, tr, forbidden)
    xx = tensors(pre, tr)
    n = len(tr)
    model = (NativeTransformer if kind == "transformer" else NativeCNN)(db, xx[0].shape[1]).to(
        DEVICE
    )
    y = torch.tensor(
        (tr[db["target"]].to_numpy(np.float32) - pre.y_mean) / pre.y_scale, device=DEVICE
    )
    w = weights(tr)
    mask = torch.tensor(MASK, device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    history = []
    scores = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0
        for ix in batches(torch.randperm(n, device=DEVICE)):
            action = torch.randint(0 if kind == "transformer" else 1, 4, (len(ix),), device=DEVICE)
            pred, z = model(*(a[ix] for a in xx), mask[action])
            loss = ((pred - y[ix]).square() * w[ix]).mean()
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.detach()) * len(ix)
        history.append(loss_sum / n)
        if validation is not None and epoch in CONFIG["epoch_candidates"]:
            p, _ = predict(model, pre, validation)
            ae = abs(p - validation[db["target"]].to_numpy(float)[:, None]).mean(1)
            for subject in sorted(validation.subject.unique()):
                scores.append(
                    dict(
                        epoch=epoch,
                        subject=subject,
                        MAE=float(ae[validation.subject.eq(subject)].mean()),
                    )
                )
    return (model.eval(), pre, history, scores)


class NativeUtility(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Dropout(0.1))
        self.output = nn.Linear(32, 4)

    def forward(self, x):
        return self.output(self.trunk(x))


class NativeGate(nn.Module):
    def __init__(self, utility):
        super().__init__()
        self.trunk = copy.deepcopy(utility.trunk)
        self.utility = copy.deepcopy(utility.output)
        self.logits = nn.Linear(32, 4)
        self.requires_grad_(True)

    def forward(self, x):
        h = self.trunk(x)
        return (self.logits(h), self.utility(h))


def native_heads(db, tr, tp, ix, emb, z):
    rows = tr.iloc[ix]
    error = abs(tp[ix] - rows[db["target"]].to_numpy(float)[:, None])
    target = error[:, :1] - error
    scale = max(float(target[:, 1:].std()), 0.1)
    best = target[:, 1:].argmax(1)
    labels = np.where(target[np.arange(len(target)), best + 1] > 0, best + 1, 0)
    seed()
    x = torch.tensor(emb, dtype=torch.float32, device=DEVICE).detach()
    y = torch.tensor(target / scale, dtype=torch.float32, device=DEVICE)
    w = weights(rows)
    label = torch.tensor(labels, device=DEVICE)
    utility = NativeUtility().to(DEVICE)
    opt = torch.optim.AdamW(utility.parameters(), lr=0.001, weight_decay=0.01)
    for _ in range(150):
        utility.train()
        loss = ((utility(x) - y).square().mean(1) * w).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    utility.eval().requires_grad_(False)
    gate = NativeGate(utility).to(DEVICE)
    opt = torch.optim.AdamW(gate.parameters(), lr=0.001, weight_decay=0.01)
    for _ in range(150):
        gate.train()
        logits, u = gate(x)
        loss = (
            (
                nn.functional.cross_entropy(logits, label, reduction="none")
                + (u - y).square().mean(1)
            )
            * w
        ).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    gate.eval()
    with torch.no_grad():
        logits, u = gate(torch.tensor(z, device=DEVICE))
        probability = logits.softmax(1).cpu().numpy()
    with torch.no_grad():
        learned = utility(torch.tensor(z, device=DEVICE)).cpu().numpy() * scale
    return (learned, probability)


def native(spec):
    fields = spec["features"]
    name = spec["dataset"]
    emg = [c for c in fields["E"] if c not in fields["C"]]
    imu = [c for c in fields["I"] if c not in fields["C"]]
    if name == "SWIFTIES":
        eg = [list(range(10 * j, 10 * (j + 1))) for j in range(5)]
        ig = [list(range(30 * j, 30 * (j + 1))) for j in range(5)]
    else:
        eg = [list(range(len(emg)))]
        ig = [list(range(len(imu)))]
    return dict(
        name=name,
        f=fields,
        E=emg,
        I=imu,
        eg=eg,
        ig=ig,
        target=spec["target"],
        acts=spec["acts"],
        grid=spec["grid"],
    )


def teachers(train, spec):
    """Each probe target uses models tuned without both outer and teacher holdouts."""
    values = pd.DataFrame(index=train.index, columns=spec["acts"], dtype=float)
    for a, b in split(train):
        pool = sorted(a.subject.unique())
        for action in spec["acts"]:
            pred, _, _ = fit_arm(train, spec, pool, action)
            values.loc[b.index, action] = pred[train.index.get_indexer(b.index)]
    return values


def transformer(train, test, spec, cycles, heads=True):
    """Choose training duration by participant-level validation error before refitting."""
    torch.set_num_threads(2)
    name = spec["dataset"]
    yasar = name == "Yasar"
    db = native(spec)
    outer = test.subject.iloc[0]
    scores = []
    for a, b in split(train):
        excluded = {outer, *b.subject.unique()}
        if yasar:
            model, _, losses = fit_predictor(a, spec["features"], CONFIG, 80, DEVICE, excluded, b)
        else:
            model, _, _, losses = fit(db, a, excluded, "transformer", 80, b)
        scores.extend(losses)
        del model
    epochs = int(pd.DataFrame(scores).groupby("epoch").MAE.mean().idxmin())
    if yasar:
        model, pre, _ = fit_predictor(train, spec["features"], CONFIG, epochs, DEVICE, {outer})
        model.eval().requires_grad_(False)
        prediction, z, _ = predict_all(model, input_tensors(pre, test, DEVICE), pre)
    else:
        model, pre, _, _ = fit(db, train, {outer}, "transformer", epochs)
        prediction, z = predict(model, pre, test)
        z = z[:, -1]
    if not heads:
        return prediction, None, None
    probe_ids = [c["probe"] for c in cycles if c["subject"] != outer]
    teacher = teachers(train, spec)
    if yasar:
        probes = train.loc[probe_ids]
        _, embeddings, _ = predict_all(model, input_tensors(pre, probes, DEVICE), pre)
        targets = teacher_utilities(probes.Borg.to_numpy(float), teacher.loc[probe_ids].to_numpy())
        utility, gate, scale = fit_heads(embeddings, targets, probes.subject, CONFIG, DEVICE)
        with torch.no_grad():
            x = torch.as_tensor(z, device=DEVICE)
            learned = utility(x).cpu().numpy() * scale
            probability = gate(x)["logits"].softmax(dim=1).cpu().numpy()
    else:
        _, training = predict(model, pre, train)
        ix = np.flatnonzero(train.row_id.isin(probe_ids))
        learned, probability = native_heads(db, train, teacher.to_numpy(), ix, training[ix, -1], z)
    return prediction, learned, probability
