"""Participant-nested representation learning and XGBoost fusion."""

from __future__ import annotations

import hashlib
import os
import random
from collections.abc import Sequence
from functools import lru_cache
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn
from torch.nn import functional as F
from xgboost import XGBRegressor

from Core.Model import fit_arm, matrix, predict_matrix
from Dataset.data_provider import ROOT, data
from Evaluation.Baselines import SEED
from Evaluation.Predictors import split
from Evaluation.Transformer import (
    DEVICE,
    FoldPreprocessor,
    NeuralPreprocessor,
    fit,
    native,
    participant_weights,
    predict,
    semantic_groups,
)


MASKS = np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=bool)
PAIR_MASKS = np.asarray([[1, 0], [0, 1], [1, 1]], dtype=bool)
CONFIG = dict(
    seed=SEED,
    learning_rate=0.001,
    weight_decay=0.01,
    gradient_clip=1.0,
    epochs=40,
    batch_size=128,
    d_model=64,
    nhead=4,
    dropout=0.1,
    ssl_temperature=0.1,
    ssl_contrastive_weight=0.1,
)
VARIANTS = {
    "XGBoost+CNN": "cnn",
    "XGBoost+Attention": "attention",
    "SSL-XGBoost": "ssl",
    "GNN-XGBoost": "gnn",
    "MOMENT-XGBoost": "moment",
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)


def _group_indices(groups: Sequence[Sequence[int]], width: int, features_per_group: int) -> Tensor:
    selected = [list(group) for group in groups]
    if len(selected) != 6 or any((len(group) != features_per_group for group in selected)):
        raise ValueError(f"Expected six semantic groups with {features_per_group} features each.")
    flat = [index for group in selected for index in group]
    if any((not isinstance(index, Integral) for index in flat)):
        raise TypeError("Semantic group indices must be integers.")
    if sorted(map(int, flat)) != list(range(width)):
        raise ValueError("Semantic groups must cover every original feature exactly once.")
    return torch.tensor(selected, dtype=torch.long)


class AttentionPool1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.score = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, encoded: Tensor) -> Tensor:
        weights = self.score(encoded).softmax(dim=-1)
        return (encoded * weights).sum(dim=-1)


class MeanPool1d(nn.Module):
    def forward(self, encoded: Tensor) -> Tensor:
        return encoded.mean(dim=-1)


class SiteConvEncoder(nn.Module):
    def __init__(
        self,
        groups: Sequence[Sequence[int]],
        input_width: int,
        features_per_group: int,
        batch_normalization: bool,
        use_attention: bool,
        dropout: float,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "group_indices", _group_indices(groups, input_width, features_per_group)
        )
        layers: list[nn.Module] = [nn.Conv1d(features_per_group, 64, kernel_size=3, padding=1)]
        if batch_normalization:
            layers.append(nn.BatchNorm1d(64))
        layers.extend((nn.GELU(), nn.Dropout(dropout)))
        self.features = nn.Sequential(*layers)
        self.pool = AttentionPool1d(64) if use_attention else MeanPool1d()

    def forward(self, inputs: Tensor) -> Tensor:
        tokens = inputs[:, self.group_indices].transpose(1, 2)
        return self.pool(self.features(tokens))


class DeepRepresentation(nn.Module):
    branch_dims = (64, 64, 32)
    input_dims = (60, 180, 6)
    latent_dim = 128

    def __init__(
        self,
        emg_groups: Sequence[Sequence[int]],
        imu_groups: Sequence[Sequence[int]],
        use_attention: bool = True,
        d_model: int = 64,
        nhead: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model != 64:
            raise ValueError("The prescribed branch/fusion token width is 64.")
        if nhead < 1 or d_model % nhead:
            raise ValueError("A positive nhead dividing the 64-D token width is required.")
        if not isinstance(use_attention, bool):
            raise TypeError("use_attention must be boolean.")
        self.use_attention = use_attention
        self.d_model = d_model
        self.emg_encoder = SiteConvEncoder(emg_groups, 60, 10, True, use_attention, dropout)
        self.imu_encoder = SiteConvEncoder(imu_groups, 180, 30, False, use_attention, dropout)
        self.pulse_encoder = nn.Sequential(
            nn.Linear(6, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 32)
        )
        if use_attention:
            self.modality_projections = nn.ModuleList(
                (nn.Linear(width, 64) for width in self.branch_dims)
            )
            self.cross_modal_attention = nn.MultiheadAttention(
                64, nhead, dropout=dropout, batch_first=True
            )
            self.latent_projection = nn.Linear(160 + 64, self.latent_dim)
        else:
            self.modality_projections = None
            self.cross_modal_attention = None
            self.latent_projection = nn.Linear(160, self.latent_dim)

    @staticmethod
    def _encode_active(encoder: nn.Module, values: Tensor, active: Tensor, width: int) -> Tensor:
        active_indices = active.nonzero(as_tuple=False).flatten()
        result = values[:, :1].expand(-1, width) * 0.0
        if active_indices.numel():
            encoded = encoder(values.index_select(0, active_indices))
            result = result.index_copy(0, active_indices, encoded)
        return result

    def forward(
        self, emg: Tensor, imu: Tensor, pulse: Tensor, available_mask: Tensor | None = None
    ) -> dict[str, Tensor | None]:
        inputs = (emg, imu, pulse)
        if emg.ndim != 2 or emg.shape[0] < 1:
            raise ValueError("Inputs must be nonempty B-by-feature tensors.")
        batch = emg.shape[0]
        for values, expected_width in zip(inputs, self.input_dims):
            if values.shape != (batch, expected_width):
                raise ValueError(f"Expected modality input shape ({batch}, {expected_width}).")
            if not values.is_floating_point():
                raise TypeError("Physiological features must be floating-point tensors.")
            if values.device != emg.device or values.dtype != emg.dtype:
                raise ValueError(
                    "All modalities must use the same device and floating-point dtype."
                )
        if available_mask is None:
            available_mask = torch.ones((batch, 3), dtype=torch.bool, device=emg.device)
        if available_mask.shape != (batch, 3) or available_mask.dtype != torch.bool:
            raise ValueError("available_mask must be a boolean B-by-3 tensor in E/I/P order.")
        if available_mask.device != emg.device:
            raise ValueError("Availability mask and input device must match.")
        if not bool(available_mask.any(dim=1).all()):
            raise ValueError("At least one physiological modality must be available per row.")
        cleaned = [
            values.masked_fill(~available_mask[:, index, None], 0.0)
            for index, values in enumerate(inputs)
        ]
        if any((not bool(torch.isfinite(values).all()) for values in cleaned)):
            raise ValueError(
                "Acquired physiological features must be finite after fold-only preprocessing."
            )
        encoders = (self.emg_encoder, self.imu_encoder, self.pulse_encoder)
        branches = [
            self._encode_active(encoder, values, available_mask[:, index], width)
            for index, (encoder, values, width) in enumerate(
                zip(encoders, cleaned, self.branch_dims)
            )
        ]
        concatenated = torch.cat(branches, dim=1)
        if concatenated.shape[1] != 160:
            raise AssertionError("The prescribed branch concatenation must have 160 features.")
        if not self.use_attention:
            return {"latent": self.latent_projection(concatenated), "attention": None}
        tokens = torch.stack(
            [projection(branch) for projection, branch in zip(self.modality_projections, branches)],
            dim=1,
        )
        tokens = tokens.masked_fill(~available_mask[:, :, None], 0.0)
        fused_tokens, attention = self.cross_modal_attention(
            tokens,
            tokens,
            tokens,
            key_padding_mask=~available_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        fused_tokens = fused_tokens.masked_fill(~available_mask[:, :, None], 0.0)
        pooled_fusion = fused_tokens.sum(dim=1) / available_mask.sum(dim=1, keepdim=True)
        attention = attention.masked_fill(~available_mask[:, :, None], 0.0)
        attention = attention.masked_fill(~available_mask[:, None, :], 0.0)
        latent = self.latent_projection(torch.cat((concatenated, pooled_fusion), dim=1))
        return {"latent": latent, "attention": attention}


def conv_params(features, config, variant):
    return dict(
        emg_groups=semantic_groups(features["E"])[0],
        imu_groups=semantic_groups(features["I"])[0],
        use_attention=variant == "attention",
        d_model=config["d_model"],
        nhead=config["nhead"],
        dropout=config["dropout"],
    )


class AuxiliaryRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(138, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, context, latent):
        return self.net(torch.cat((context, latent), dim=1)).squeeze(-1)


def fit_conv(training, features, config, variant, forbidden, device):
    seed_everything(config["seed"])
    pre = FoldPreprocessor(features).fit(training, forbidden)
    x = tuple((torch.as_tensor(a, device=device) for a in pre.transform(training)))
    y = torch.as_tensor(
        (training.Borg.to_numpy(np.float32) - pre.y_mean) / pre.y_scale, device=device
    )
    weights = torch.as_tensor(participant_weights(training.subject), device=device)
    masks = torch.as_tensor(MASKS, device=device)
    model = DeepRepresentation(**conv_params(features, config, variant)).to(device)
    auxiliary = AuxiliaryRegressor().to(device)
    parameters = list(model.parameters()) + list(auxiliary.parameters())
    opt = torch.optim.AdamW(
        parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    history = []
    for epoch in range(config["epochs"]):
        model.train()
        auxiliary.train()
        order = torch.randperm(len(training), device=device)
        loss_sum = 0.0
        for idx in order.split(config["batch_size"]):
            availability = masks[torch.randint(4, (len(idx),), device=device)]
            latent = model(*(a[idx] for a in x[1:]), available_mask=availability)["latent"]
            pred = auxiliary(x[0][idx], latent)
            loss = ((pred - y[idx]).square() * weights[idx]).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite representation loss.")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, config["gradient_clip"])
            opt.step()
            loss_sum += float(loss.detach()) * len(idx)
        history.append(loss_sum / len(training))
    return (model.eval(), pre, history)


@torch.no_grad()
def conv_features(model, pre, rows, device, batch_size=256):
    model.eval()
    x = tuple((torch.as_tensor(a, device=device) for a in pre.transform(rows)))[1:]
    masks = torch.as_tensor(MASKS, device=device)
    output = []
    for a in range(4):
        chunks = []
        for start in range(0, len(rows), batch_size):
            xb = tuple((v[start : start + batch_size] for v in x))
            z = model(*xb, available_mask=masks[a].expand(len(xb[0]), -1))["latent"]
            chunks.append(z.cpu().numpy())
        output.append(np.concatenate(chunks))
    return np.stack(output)


class SignalBranch(nn.Module):
    def __init__(self, channels, d=48):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(channels, d, 7, stride=4, padding=3),
            nn.GELU(),
            nn.Conv1d(d, d, 3, stride=4, padding=1),
            nn.GELU(),
        )
        self.position = nn.Parameter(torch.zeros(1, 32, d))
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d, 4, dim_feedforward=96, dropout=0.1, batch_first=True, norm_first=True
            ),
            1,
            enable_nested_tensor=False,
        )

    def forward(self, x):
        z = self.cnn(x).transpose(1, 2) + self.position
        return self.transformer(z).mean(1)


class SSLRepresentation(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([SignalBranch(n) for n in (6, 36, 1)])
        self.fusion = nn.Sequential(nn.Linear(147, 128), nn.GELU(), nn.LayerNorm(128))
        self.decode_start = nn.Linear(128, 48 * 32)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(48, 48, 4, stride=4),
            nn.GELU(),
            nn.ConvTranspose1d(48, 43, 4, stride=4),
        )
        self.project = nn.Linear(48, 64)

    def forward(self, signals, availability):
        slices = (slice(0, 6), slice(6, 42), slice(42, 43))
        parts = torch.stack(
            [
                branch(torch.where(availability[:, i, None, None], signals[:, s], 0.0))
                for i, (branch, s) in enumerate(zip(self.branches, slices))
            ],
            1,
        )
        masked = parts * availability[:, :, None]
        z = self.fusion(torch.cat([masked.flatten(1), availability.float()], 1))
        return dict(latent=z, parts=parts)

    def reconstruction(self, z):
        return self.decoder(self.decode_start(z).reshape(-1, 48, 32))

    def contrastive(self, signals, cycle_ids, temperature):
        all_present = torch.ones((len(signals), 3), device=signals.device, dtype=torch.bool)
        parts = self(signals, all_present)["parts"]
        parts = F.normalize(self.project(parts), dim=-1)
        positive = cycle_ids[:, None].eq(cycle_ids[None, :]).float()
        positive = positive / positive.sum(1, keepdim=True)
        per_row = torch.zeros(len(signals), device=signals.device)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            logit = parts[:, i] @ parts[:, j].T / temperature
            per_row += -(F.log_softmax(logit, dim=1) * positive).sum(1)
            per_row += -(F.log_softmax(logit.T, dim=1) * positive).sum(1)
        return per_row / 6


def graph_edges():
    adjacency = torch.eye(13, dtype=torch.bool)
    for i in range(6):
        for j in range(6):
            adjacency[i, j] = True
        for j in (9, 11):
            adjacency[i, j] = adjacency[j, i] = True
    for i, j in ((8, 10), (10, 9), (9, 11), (11, 6), (6, 7), (12, 7), (12, 10)):
        adjacency[i, j] = adjacency[j, i] = True
    return adjacency


class GATLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(48, 48, bias=False)
        self.query = nn.Parameter(torch.empty(4, 12))
        self.key = nn.Parameter(torch.empty(4, 12))
        nn.init.xavier_uniform_(self.query)
        nn.init.xavier_uniform_(self.key)
        self.norm = nn.LayerNorm(48)

    def forward(self, x, adj, available):
        z = self.linear(x).reshape(-1, 13, 4, 12)
        q = (z * self.query).sum(-1)
        k = (z * self.key).sum(-1)
        logits = F.leaky_relu(q[:, :, None, :] + k[:, None, :, :], 0.2)
        allowed = adj[None] & available[:, None, :] & available[:, :, None]
        allowed = allowed | torch.eye(13, device=x.device, dtype=torch.bool)[None]
        attention = logits.masked_fill(~allowed[:, :, :, None], -1000000000.0).softmax(2)
        out = torch.einsum("bijh,bjhd->bihd", attention, z).flatten(2)
        return self.norm(x + F.gelu(out)) * available[:, :, None]


class GraphRepresentation(nn.Module):
    def __init__(self, emg_groups, imu_groups):
        super().__init__()
        self.emg_groups = emg_groups
        self.imu_groups = imu_groups
        self.emg = nn.Linear(10, 48)
        self.imu = nn.Linear(30, 48)
        self.pulse = nn.Linear(6, 48)
        self.types = nn.Parameter(torch.zeros(13, 48))
        self.layers = nn.ModuleList([GATLayer(), GATLayer()])
        self.register_buffer("adjacency", graph_edges())
        self.fusion = nn.Sequential(nn.Linear(51, 128), nn.GELU(), nn.LayerNorm(128))

    def forward(self, emg, imu, pulse, availability):
        e = torch.where(availability[:, 0, None], emg, 0.0)
        i = torch.where(availability[:, 1, None], imu, 0.0)
        p = torch.where(availability[:, 2, None], pulse, 0.0)
        nodes = torch.stack(
            [
                *[self.emg(e[:, g]) for g in self.emg_groups],
                *[self.imu(i[:, g]) for g in self.imu_groups],
                self.pulse(p),
            ],
            1,
        )
        visible = torch.cat(
            [
                availability[:, 0, None].expand(-1, 6),
                availability[:, 1, None].expand(-1, 6),
                availability[:, 2, None],
            ],
            1,
        )
        x = (F.gelu(nodes) + self.types) * visible[:, :, None]
        for layer in self.layers:
            x = layer(x, self.adjacency, visible)
        pooled = x.sum(1) / visible.sum(1, keepdim=True).clamp_min(1)
        return dict(latent=self.fusion(torch.cat([pooled, availability.float()], 1)))


class SignalNormalizer:
    def fit(self, signals, training, forbidden):
        self.fit_subjects = sorted(training.subject.unique())
        if set(self.fit_subjects) & set(forbidden):
            raise ValueError("Signal scaler leakage")
        data = signals[training.row_id.to_numpy(int)].astype(np.float64)
        self.mean = data.mean(axis=(0, 2))[None, :, None]
        self.scale = np.maximum(data.std(axis=(0, 2)), 1e-06)[None, :, None]
        return self

    def transform(self, signals, rows):
        return ((signals[rows.row_id.to_numpy(int)] - self.mean) / self.scale).astype(np.float32)


class FoundationProjection:
    def fit(self, array, training, forbidden):
        self.fit_subjects = sorted(training.subject.unique())
        if set(self.fit_subjects) & set(forbidden):
            raise ValueError("Projection leakage")
        self.scaler = StandardScaler()
        self.pca = PCA(128, svd_solver="full")
        data = np.concatenate([self.masked(array, training, m) for m in MASKS])
        self.pca.fit(self.scaler.fit_transform(data))
        return self

    def masked(self, array, rows, mask):
        a = np.where(np.asarray(mask)[None, :, None], array[rows.row_id.to_numpy(int)], 0.0)
        return np.column_stack([a.reshape(len(rows), -1), np.broadcast_to(mask, (len(rows), 3))])

    def transform(self, array, rows):
        return np.stack(
            [
                self.pca.transform(self.scaler.transform(self.masked(array, rows, m))).astype(
                    np.float32
                )
                for m in MASKS
            ]
        )


def graph_params(features, config, variant):
    if variant == "ssl":
        return {}
    return dict(
        emg_groups=semantic_groups(features["E"])[0], imu_groups=semantic_groups(features["I"])[0]
    )


def fit_graph(training, features, config, variant, forbidden, device, signals, groups):
    seed_everything(config["seed"])
    weights = torch.as_tensor(participant_weights(training.subject), device=device)
    masks = torch.as_tensor(MASKS, device=device)
    history = []
    if variant == "ssl":
        pre = SignalNormalizer().fit(signals, training, forbidden)
        x = torch.as_tensor(pre.transform(signals, training), device=device)
        g = torch.as_tensor(groups[training.row_id.to_numpy(int)], device=device)
        model = SSLRepresentation().to(device)
        parameters = list(model.parameters())
        auxiliary = None
    else:
        pre = FoldPreprocessor(features).fit(training, forbidden)
        x = tuple((torch.as_tensor(a, device=device) for a in pre.transform(training)))
        y = torch.as_tensor(
            (training.Borg.to_numpy(np.float32) - pre.y_mean) / pre.y_scale, device=device
        )
        model = GraphRepresentation(**graph_params(features, config, variant)).to(device)
        auxiliary = nn.Sequential(nn.Linear(138, 64), nn.GELU(), nn.Linear(64, 1)).to(device)
        parameters = list(model.parameters()) + list(auxiliary.parameters())
    opt = torch.optim.AdamW(
        parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    for epoch in range(config["epochs"]):
        model.train()
        total = 0.0
        if auxiliary is not None:
            auxiliary.train()
        for idx in torch.randperm(len(training), device=device).split(config["batch_size"]):
            if variant == "ssl":
                patterns = torch.tensor(
                    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]],
                    device=device,
                    dtype=torch.bool,
                )
                availability = patterns[torch.randint(6, (len(idx),), device=device)]
                z = model(x[idx], availability)["latent"]
                prediction = model.reconstruction(z)
                per_mod = torch.stack(
                    [
                        (prediction[:, s] - x[idx][:, s]).square().mean((1, 2))
                        for s in (slice(0, 6), slice(6, 42), slice(42, 43))
                    ],
                    1,
                )
                reconstruction = (per_mod * ~availability).sum(1) / (~availability).sum(1)
                contrast = model.contrastive(x[idx], g[idx], config["ssl_temperature"])
                loss = (
                    (reconstruction + config["ssl_contrastive_weight"] * contrast) * weights[idx]
                ).mean()
            else:
                availability = masks[torch.randint(4, (len(idx),), device=device)]
                latent = model(*(a[idx] for a in x[1:]), availability)["latent"]
                prediction = auxiliary(torch.cat((x[0][idx], latent), 1)).squeeze(-1)
                loss = ((prediction - y[idx]).square() * weights[idx]).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, config["gradient_clip"])
            opt.step()
            total += float(loss.detach()) * len(idx)
        history.append(total / len(training))
    return (model.eval(), pre, history)


@torch.no_grad()
def graph_features(model, pre, rows, device, variant, signals, batch_size=128):
    model.eval()
    masks = torch.as_tensor(MASKS, device=device)
    x = (
        torch.as_tensor(pre.transform(signals, rows), device=device)
        if variant == "ssl"
        else tuple((torch.as_tensor(a, device=device) for a in pre.transform(rows)))[1:]
    )
    output = []
    for a in range(4):
        chunks = []
        for start in range(0, len(rows), batch_size):
            n = min(batch_size, len(rows) - start)
            mask = masks[a].expand(n, -1)
            z = (
                model(x[start : start + n], mask)["latent"]
                if variant == "ssl"
                else model(*(v[start : start + n] for v in x), mask)["latent"]
            )
            chunks.append(z.cpu().numpy())
        output.append(np.concatenate(chunks))
    return np.stack(output)


class SiteEncoder(nn.Module):
    def __init__(self, groups, batchnorm):
        super().__init__()
        self.register_buffer("indices", torch.tensor(groups, dtype=torch.long))
        self.conv = nn.Conv1d(len(groups[0]), 64, 3, padding=1)
        self.bn = nn.BatchNorm1d(64) if batchnorm else None
        self.dropout = nn.Dropout(0.1)
        self.score = nn.Conv1d(64, 1, 1)

    def forward(self, x):
        z = self.conv(x[:, self.indices].transpose(1, 2))
        if self.bn is not None:
            z = (
                F.batch_norm(
                    z,
                    self.bn.running_mean,
                    self.bn.running_var,
                    self.bn.weight,
                    self.bn.bias,
                    False,
                    0.0,
                    self.bn.eps,
                )
                if self.training and z.shape[0] * z.shape[2] < 2
                else self.bn(z)
            )
        z = self.dropout(F.gelu(z))
        return (z * self.score(z).softmax(-1)).sum(-1)


class AttentionRepresentation(nn.Module):
    def __init__(self, eg, ig):
        super().__init__()
        self.branches = nn.ModuleList([SiteEncoder(eg, True), SiteEncoder(ig, False)])
        self.projections = nn.ModuleList([nn.Linear(64, 64), nn.Linear(64, 64)])
        self.attention = nn.MultiheadAttention(64, 4, dropout=0.1, batch_first=True)
        self.output = nn.Linear(192, 128)

    def forward(self, e, i, mask):
        parts = []
        for j, (branch, values) in enumerate(zip(self.branches, [e, i])):
            clean = values.masked_fill(~mask[:, j, None], 0.0)
            ix = mask[:, j].nonzero().flatten()
            z = clean[:, :1].expand(-1, 64) * 0.0
            if len(ix):
                z = z.index_copy(0, ix, branch(clean[ix]))
            parts.append(z)
        tokens = torch.stack([p(z) for p, z in zip(self.projections, parts)], 1).masked_fill(
            ~mask[:, :, None], 0.0
        )
        fused = self.attention(tokens, tokens, tokens, key_padding_mask=~mask, need_weights=False)[
            0
        ].masked_fill(~mask[:, :, None], 0.0)
        pooled = fused.sum(1) / mask.sum(1, keepdim=True)
        return self.output(torch.cat([*parts, pooled], 1))


class PairedGATLayer(nn.Module):
    def __init__(self, nodes):
        super().__init__()
        self.nodes = nodes
        self.linear = nn.Linear(48, 48, bias=False)
        self.query = nn.Parameter(torch.empty(4, 12))
        self.key = nn.Parameter(torch.empty(4, 12))
        nn.init.xavier_uniform_(self.query)
        nn.init.xavier_uniform_(self.key)
        self.norm = nn.LayerNorm(48)

    def forward(self, x, adj, available):
        z = self.linear(x).reshape(-1, self.nodes, 4, 12)
        q = (z * self.query).sum(-1)
        k = (z * self.key).sum(-1)
        logits = F.leaky_relu(q[:, :, None, :] + k[:, None, :, :], 0.2)
        allowed = (
            adj[None] & available[:, None, :] & available[:, :, None]
            | torch.eye(self.nodes, device=x.device, dtype=torch.bool)[None]
        )
        attention = logits.masked_fill(~allowed[:, :, :, None], -1000000000.0).softmax(2)
        out = torch.einsum("bijh,bjhd->bihd", attention, z).flatten(2)
        return self.norm(x + F.gelu(out)) * available[:, :, None]


class PairedGraphRepresentation(nn.Module):
    def __init__(self, eg, ig):
        super().__init__()
        self.eg = eg
        self.ig = ig
        ne, ni = (len(eg), len(ig))
        nodes = ne + ni
        self.emg = nn.Linear(len(eg[0]), 48)
        self.imu = nn.Linear(len(ig[0]), 48)
        self.types = nn.Parameter(torch.zeros(nodes, 48))
        self.layers = nn.ModuleList([PairedGATLayer(nodes), PairedGATLayer(nodes)])
        adj = torch.eye(nodes, dtype=torch.bool)
        if nodes == 2:
            adj[:] = True
        else:
            assert (ne, ni) == (5, 5)
            adj[:ne, :ne] = True
            for a, b in [(1, 0), (0, 2), (2, 3), (3, 4)]:
                adj[ne + a, ne + b] = adj[ne + b, ne + a] = True
            for e in range(ne):
                for i in [0, 2]:
                    adj[e, ne + i] = adj[ne + i, e] = True
        self.register_buffer("adjacency", adj)
        self.fusion = nn.Sequential(nn.Linear(50, 128), nn.GELU(), nn.LayerNorm(128))

    def forward(self, e, i, mask):
        e = e.masked_fill(~mask[:, 0, None], 0.0)
        i = i.masked_fill(~mask[:, 1, None], 0.0)
        nodes = torch.stack(
            [*[self.emg(e[:, g]) for g in self.eg], *[self.imu(i[:, g]) for g in self.ig]], 1
        )
        visible = torch.cat(
            [mask[:, 0, None].expand(-1, len(self.eg)), mask[:, 1, None].expand(-1, len(self.ig))],
            1,
        )
        x = (F.gelu(nodes) + self.types) * visible[:, :, None]
        for layer in self.layers:
            x = layer(x, self.adjacency, visible)
        pooled = x.sum(1) / visible.sum(1, keepdim=True).clamp_min(1)
        return self.fusion(torch.cat([pooled, mask.float()], 1))


class PairedSignalBranch(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(channels, 48, 7, stride=4, padding=3),
            nn.GELU(),
            nn.Conv1d(48, 48, 3, stride=4, padding=1),
            nn.GELU(),
        )
        self.position = nn.Parameter(torch.zeros(1, 32, 48))
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(48, 4, 96, 0.1, batch_first=True, norm_first=True),
            1,
            enable_nested_tensor=False,
        )

    def forward(self, x):
        return self.transformer(self.cnn(x).transpose(1, 2) + self.position).mean(1)


class PairedSSLRepresentation(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([PairedSignalBranch(5), PairedSignalBranch(30)])
        self.fusion = nn.Sequential(nn.Linear(98, 128), nn.GELU(), nn.LayerNorm(128))
        self.decode_start = nn.Linear(128, 48 * 32)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(48, 48, 4, stride=4),
            nn.GELU(),
            nn.ConvTranspose1d(48, 35, 4, stride=4),
        )
        self.project = nn.Linear(48, 64)

    def forward(self, signals, mask, parts=False):
        branches = torch.stack(
            [
                branch(torch.where(mask[:, j, None, None], signals[:, s], 0.0))
                for j, (branch, s) in enumerate(zip(self.branches, [slice(0, 5), slice(5, 35)]))
            ],
            1,
        )
        latent = self.fusion(torch.cat([(branches * mask[:, :, None]).flatten(1), mask.float()], 1))
        return (latent, branches) if parts else latent

    def reconstruction(self, z):
        return self.decoder(self.decode_start(z).reshape(-1, 48, 32))

    def contrastive(self, signals, cycleids):
        _, parts = self(
            signals, torch.ones((len(signals), 2), device=signals.device, dtype=torch.bool), True
        )
        parts = F.normalize(self.project(parts), dim=-1)
        positive = cycleids[:, None].eq(cycleids[None, :]).float()
        positive /= positive.sum(1, keepdim=True)
        logits = parts[:, 0] @ parts[:, 1].T / 0.1
        return (
            -(F.log_softmax(logits, 1) * positive).sum(1)
            - (F.log_softmax(logits.T, 1) * positive).sum(1)
        ) / 2


def pair_features(db, tr, ev, variant, outer, final, signals=None, groups=None):
    seed_everything(SEED)
    pre = NeuralPreprocessor().fit(db, tr, {outer, *ev.subject.unique()})
    xx = tuple((torch.tensor(x, device=DEVICE) for x in pre.transform(tr)))
    weights = 1 / tr.groupby("subject").subject.transform("size").to_numpy(float)
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=DEVICE)
    masks = torch.tensor(PAIR_MASKS, device=DEVICE)
    if variant == "ssl":
        raw = np.asarray(signals[tr.row_id], np.float64)
        mean = raw.mean((0, 2))[None, :, None]
        scale = np.maximum(raw.std((0, 2)), 1e-06)[None, :, None]
        signal_tensor = torch.tensor(((raw - mean) / scale).astype(np.float32), device=DEVICE)
        g = torch.tensor(groups[tr.row_id], device=DEVICE)
        model = PairedSSLRepresentation().to(DEVICE)
        aux = None
        parameters = list(model.parameters())
        batch = 128
    else:
        model = (AttentionRepresentation if variant == "attention" else PairedGraphRepresentation)(
            db["eg"], db["ig"]
        ).to(DEVICE)
        aux = nn.Sequential(nn.Linear(xx[0].shape[1] + 128, 64), nn.GELU(), nn.Linear(64, 1)).to(
            DEVICE
        )
        parameters = list(model.parameters()) + list(aux.parameters())
        batch = 256 if variant == "attention" else 128
        y = torch.tensor(
            (tr[db["target"]].to_numpy(np.float32) - pre.y_mean) / pre.y_scale, device=DEVICE
        )
        mean = scale = None
    optimizer = torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)
    history = []
    for epoch in range(40):
        model.train()
        total = 0.0
        if aux is not None:
            aux.train()
        chunks = list(torch.randperm(len(tr), device=DEVICE).split(batch))
        if len(chunks) > 1 and len(chunks[-1]) < 8:
            chunks[-2] = torch.cat(chunks[-2:])
            chunks.pop()
        for ix in chunks:
            mask = masks[torch.randint(2 if variant == "ssl" else 3, (len(ix),), device=DEVICE)]
            if variant == "ssl":
                latent = model(signal_tensor[ix], mask)
                reconstructed = model.reconstruction(latent)
                permod = torch.stack(
                    [
                        (reconstructed[:, s] - signal_tensor[ix][:, s]).square().mean((1, 2))
                        for s in [slice(0, 5), slice(5, 35)]
                    ],
                    1,
                )
                loss = (
                    (
                        (permod * ~mask).sum(1) / (~mask).sum(1)
                        + 0.1 * model.contrastive(signal_tensor[ix], g[ix])
                    )
                    * weights[ix]
                ).mean()
            else:
                latent = model(xx[1][ix], xx[2][ix], mask)
                prediction = aux(torch.cat([xx[0][ix], latent], 1)).squeeze(-1)
                loss = ((prediction - y[ix]).square() * weights[ix]).mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(ix)
        history.append(total / len(tr))
    model.eval()

    @torch.no_grad()
    def latent(rows, bs):
        if variant == "ssl":
            x = torch.tensor(
                ((np.asarray(signals[rows.row_id], np.float64) - mean) / scale).astype(np.float32),
                device=DEVICE,
            )
        else:
            x = tuple((torch.tensor(a, device=DEVICE) for a in pre.transform(rows)))
        values = []
        for mask in masks:
            parts = []
            for st in range(0, len(rows), bs):
                count = min(bs, len(rows) - st)
                maskbatch = mask.expand(count, -1)
                z = (
                    model(x[st : st + count], maskbatch)
                    if variant == "ssl"
                    else model(x[1][st : st + count], x[2][st : st + count], maskbatch)
                )
                parts.append(z.cpu().numpy())
            values.append(np.concatenate(parts))
        return np.stack(values, 1)

    zt = latent(tr, batch)
    zv = latent(ev, 1 if final else batch)
    assert (
        zt.shape == (len(tr), 3, 128)
        and zv.shape == (len(ev), 3, 128)
        and np.isfinite(zt).all()
        and np.isfinite(zv).all()
    )
    return (zt, zv)


def masked(v):
    n = len(v)
    out = []
    for mask in ([1, 0], [0, 1], [1, 1]):
        out.append(
            np.column_stack(
                [(v * np.array(mask)[None, :, None]).reshape(n, -1), np.broadcast_to(mask, (n, 2))]
            )
        )
    return np.stack(out, 1)


@lru_cache(maxsize=1)
def signals(name):
    path = ROOT / name / "processed_data" / f"{name}_signals.npz"
    with np.load(path, allow_pickle=False) as z:
        return z["signals"]


@lru_cache(maxsize=1)
def moment(name):
    """Process each channel independently, then pool within the observed modalities."""
    from huggingface_hub import snapshot_download
    from momentfm import MOMENTPipeline

    folder = os.environ.get("MOMENT_DIR")
    if not folder:
        folder = snapshot_download(
            "AutonLab/MOMENT-1-small",
            revision="411e288267f82cce86296dbe4d6c8bc533cc162f",
            allow_patterns=["config.json", "model.safetensors"],
            local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
        )
    checks = {
        "config.json": "6456b8e6f017323e8ef372c338c993380e246cb6291ffb8ca21fe7dfc53d0a6f",
        "model.safetensors": "785e6c6f57ffa7cac7e2a1fff6369618d49f2f441563ddea76c866231e5aa877",
    }
    for filename, expected in checks.items():
        with (Path(folder) / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected MOMENT file: {filename}")
    seed_everything(SEED)
    model = MOMENTPipeline.from_pretrained(str(folder), model_kwargs={"task_name": "embedding"})
    model.init()
    model.eval().requires_grad_(False).to(DEVICE)
    windows = signals(name)
    split_at = {"Yasar": [6, 42], "SWIFTIES": [5], "Thomas": [1]}[name]
    result = None
    with torch.inference_mode():
        for i, sample in enumerate(windows):
            if not np.isfinite(sample).all():
                if name != "Thomas" or not np.isnan(sample).all():
                    raise ValueError("Invalid signal window")
                continue
            x = torch.from_numpy(sample[:, None, :]).to(DEVICE)
            mask = torch.ones(sample.shape, device=DEVICE)
            z = model(x_enc=x, input_mask=mask).embeddings.cpu().numpy()
            if result is None:
                result = np.full((len(windows), len(split_at) + 1, z.shape[-1]), np.nan, np.float32)
            result[i] = np.stack([g.mean(0) for g in np.split(z, split_at)])
    if result is None:
        raise ValueError("No observed signal windows")
    return result


def projection(name, train, test):
    array = moment(name)
    if name == "Yasar":
        pre = FoundationProjection().fit(array, train, test.subject.unique())
        return (
            train,
            test,
            pre.transform(array, train).swapaxes(0, 1),
            pre.transform(array, test).swapaxes(0, 1),
        )
    valid = np.isfinite(array).all((1, 2))
    a = train[valid[train.row_id]]
    b = test[valid[test.row_id]]
    if len(a) < 128 or b.empty:
        raise ValueError("Insufficient raw support for projection.")
    x, v = masked(array[a.row_id]), masked(array[b.row_id])
    source = x.reshape(-1, x.shape[-1])
    scaler = StandardScaler().fit(source)
    pca = PCA(n_components=128, svd_solver="full", random_state=SEED).fit(scaler.transform(source))
    z = pca.transform(scaler.transform(source)).reshape(len(a), 3, 128)
    u = pca.transform(scaler.transform(v.reshape(-1, v.shape[-1]))).reshape(len(b), 3, 128)
    return a, b, z, u


def encode(spec, train, test, variant, outer, final):
    name = spec["dataset"]
    if variant == "moment":
        return projection(name, train, test)
    windows, groups = None, None
    if variant == "ssl":
        windows = signals(name)
        groups = np.arange(len(windows), dtype=int) + 10000
        a, _, _ = data(name)
        for k, cycle in enumerate(a["reg"]):
            groups[[cycle["probe"], *cycle["futures"]]] = k
    excluded = {outer, *test.subject.unique()}
    if name == "Yasar":
        fields = spec["features"]
        if variant in {"cnn", "attention"}:
            config = dict(CONFIG, batch_size=256)
            model, pre, _ = fit_conv(train, fields, config, variant, excluded, DEVICE)
            z = conv_features(model, pre, train, DEVICE, 256)
            v = conv_features(model, pre, test, DEVICE, 1 if final else 256)
        else:
            model, pre, _ = fit_graph(
                train, fields, CONFIG, variant, excluded, DEVICE, windows, groups
            )
            z = graph_features(model, pre, train, DEVICE, variant, windows, 128)
            v = graph_features(model, pre, test, DEVICE, variant, windows, 1 if final else 128)
        return train, test, z.swapaxes(0, 1), v.swapaxes(0, 1)
    db = native(spec)
    if variant == "cnn":
        model, pre, _, _ = fit(db, train, excluded, "cnn", 40)
        _, z = predict(model, pre, train)
        _, v = predict(model, pre, test)
    else:
        z, v = pair_features(db, train, test, variant, outer, final, windows, groups)
    return train, test, z, v


def augment(spec, action, j, partition):
    train, test, z, v = partition
    cols = spec["features"][action]
    x, prep = matrix(train, spec, cols)
    val = predict_matrix(test, cols, prep)
    return train, test, np.column_stack([x, z[:, j]]), np.column_stack([val, v[:, j]])


def fusion(train, test, spec, method):
    variant = VARIANTS[method]
    outer = test.subject.iloc[0]
    target = spec["target"]
    pairs = [encode(spec, a, b, variant, outer, False) for a, b in split(train)]
    final = encode(spec, train, test, variant, outer, True)
    out = np.full((len(test), len(spec["acts"])), np.nan)
    both = pd.concat([train, test]).sort_index()
    baseline = fit_arm(both, spec, sorted(train.subject.unique()), "C")[0]
    out[:, 0] = baseline[test.row_id]
    for j, action in enumerate(spec["acts"][1:]):
        inner = [augment(spec, action, j, p) for p in pairs]
        scores = []
        grid = [dict(p, random_state=SEED, n_jobs=1) for p in spec["grid"]]
        for params in grid:
            values = []
            for a, b, x, v in inner:
                model = XGBRegressor(**params).fit(x, a[target].to_numpy(float), verbose=False)
                err = np.abs(model.predict(v).astype(float) - b[target].to_numpy(float))
                values.extend(pd.Series(err).groupby(b.subject.to_numpy()).mean())
            scores.append(np.mean(values))
        a, b, x, v = augment(spec, action, j, final)
        model = XGBRegressor(**grid[int(np.argmin(scores))]).fit(
            x, a[target].to_numpy(float), verbose=False
        )
        out[test.index.get_indexer(b.index), j + 1] = model.predict(v)
    return out
