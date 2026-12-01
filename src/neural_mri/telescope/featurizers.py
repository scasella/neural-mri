"""Grassmannian Block-Sparse Featurizer (BSF) and parameter/L0-matched 1D ScalarTopKSAE.

Both featurizers train strictly in float32 on MPS from cached float16 activations,
with zero access to stream tags or ground-truth audit labels.
"""

from __future__ import annotations

import gc
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neural_mri.models.loader import cleanup, seed_all
from neural_mri.telescope import PhaseMemoryProfiler, read_json, save_json


def retract_grassmannian_qr(D: torch.Tensor) -> torch.Tensor:
    """Exact sign-stabilized QR retraction onto St(b, d) for shape (G, d_model, b)."""
    Q, R = torch.linalg.qr(D)
    signs = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return Q * signs.unsqueeze(-2)


def retract_grassmannian(D: torch.Tensor) -> torch.Tensor:
    """Retract D of shape (G, d_model, b) onto the Stiefel/Grassmannian manifold D_g^T D_g = I_b.

    Uses 2-pass Modified Gram-Schmidt on MPS when b <= 8 (algebraically identical to unique
    positive-R QR to ~1e-7 without CPU fallback) and falls back to torch.linalg.qr otherwise.
    """
    b = D.shape[-1]
    if D.device.type == "mps" and b <= 8:
        cols = [D[..., j].clone() for j in range(b)]
        min_norm = None
        for _ in range(2):
            for j in range(b):
                v = cols[j]
                for i in range(j):
                    qi = cols[i]
                    v = v - (qi * v).sum(dim=-1, keepdim=True) * qi
                norm = v.norm(dim=-1, keepdim=True)
                n_min = norm.min()
                min_norm = n_min if min_norm is None else torch.minimum(min_norm, n_min)
                cols[j] = v / norm.clamp_min(1e-8)
        if float(min_norm.item()) > 1e-6:
            return torch.stack(cols, dim=-1)
    return retract_grassmannian_qr(D)


class GrassmannianBSF(nn.Module):
    """Grassmannian Block-Sparse Featurizer with G orthonormal b-D subspace blocks."""

    def __init__(
        self,
        d_model: int,
        n_blocks: int = 512,
        block_size: int = 4,
        k_blocks: int = 6,
        k_aux: int = 16,
        aux_alpha: float = 1.0 / 32.0,
        dead_window: int = 4096,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_blocks = int(n_blocks)
        self.block_size = int(block_size)
        self.k_blocks = int(k_blocks)
        self.k_aux = int(k_aux)
        self.aux_alpha = float(aux_alpha)
        self.dead_window = int(dead_window)

        self.W_enc = nn.Parameter(
            torch.empty(self.n_blocks * self.block_size, self.d_model, dtype=torch.float32)
        )
        self.b_enc = nn.Parameter(
            torch.zeros(self.n_blocks, self.block_size, dtype=torch.float32)
        )
        self.D = nn.Parameter(
            torch.empty(self.n_blocks, self.d_model, self.block_size, dtype=torch.float32)
        )
        self.b_dec = nn.Parameter(torch.zeros(self.d_model, dtype=torch.float32))
        self.register_buffer(
            "tokens_since_fired", torch.zeros(self.n_blocks, dtype=torch.long)
        )
        self._init_random()

    def _init_random(self) -> None:
        with torch.no_grad():
            raw = torch.randn(self.n_blocks, self.d_model, self.block_size, dtype=torch.float32)
            self.D.data.copy_(retract_grassmannian_qr(raw))
            self.W_enc.data.copy_(
                self.D.data.transpose(1, 2).reshape(
                    self.n_blocks * self.block_size, self.d_model
                )
            )
            self.b_enc.data.zero_()
            self.b_dec.data.zero_()

    @torch.no_grad()
    def init_from_data(self, x_sample: torch.Tensor, generator: torch.Generator | None = None) -> None:
        """Warm-start b_dec=0, D from QR-orthonormalized local SVD clusters of training activations, W_enc = D^T."""
        dev = self.D.device
        x_cpu = x_sample.detach().to("cpu", dtype=torch.float32)
        n_samp = len(x_cpu)
        seed_val = int(generator.initial_seed() % (2**31 - 1)) if generator is not None else 42

        if n_samp >= self.n_blocks * self.block_size * 2:
            # Unsupervised Broad-Domain Anchor + Centered-PCA warm-start:
            # Partition into G//4 semantic domains (or G when G < 32); for each domain allocate
            # 1 uncentered SVD anchor block (capturing domain mean energy for high FVE) and
            # 3 centered-PCA blocks (PCs 1..4, 5..8, 9..12 around the domain mean, yielding
            # natural opposing-pole manifolds around the Top-K origin void).
            from sklearn.cluster import MiniBatchKMeans

            x_np = x_cpu.numpy()
            rng_np = np.random.default_rng(seed_val)
            if n_samp > 6144:
                sub_idx = rng_np.choice(n_samp, size=6144, replace=False)
                x_fit = x_np[sub_idx]
            else:
                x_fit = x_np
            grouped = self.n_blocks >= 32 and self.n_blocks % 4 == 0
            n_dom = self.n_blocks // 4 if grouped else self.n_blocks
            x_unit = x_fit / np.clip(np.linalg.norm(x_fit, axis=1, keepdims=True), 1e-8, None)
            km = MiniBatchKMeans(
                n_clusters=n_dom,
                batch_size=min(2048, len(x_unit)),
                n_init=3,
                max_iter=35,
                random_state=seed_val,
            )
            lbls = km.fit_predict(x_unit)
            D_init = np.zeros((self.n_blocks, self.d_model, self.block_size), dtype=np.float32)
            g_ptr = 0
            for dom in range(n_dom):
                pts = x_fit[lbls == dom]
                min_pts = self.block_size * 4 if grouped else self.block_size + 2
                if len(pts) >= min_pts:
                    sub = (
                        pts
                        if len(pts) <= 256
                        else pts[rng_np.choice(len(pts), 256, replace=False)]
                    )
                    _, _, Vt_u = np.linalg.svd(sub, full_matrices=False)
                    D_init[g_ptr] = Vt_u[: self.block_size].T
                    g_ptr += 1
                    if grouped:
                        sub_c = sub - sub.mean(axis=0, keepdims=True)
                        _, _, Vt_c = np.linalg.svd(sub_c, full_matrices=False)
                        for j in range(3):
                            lo = j * self.block_size
                            hi = (j + 1) * self.block_size
                            if hi <= Vt_c.shape[0]:
                                D_init[g_ptr] = Vt_c[lo:hi].T
                            else:
                                D_init[g_ptr] = x_fit[
                                    rng_np.choice(len(x_fit), self.block_size, replace=False)
                                ].T
                            g_ptr += 1
                else:
                    for _ in range(4 if grouped else 1):
                        D_init[g_ptr] = x_fit[
                            rng_np.choice(len(x_fit), self.block_size, replace=False)
                        ].T
                        g_ptr += 1
            del x_unit, lbls, km
            raw = torch.from_numpy(D_init) + 0.01 * torch.randn(
                (self.n_blocks, self.d_model, self.block_size), generator=generator
            )
        else:
            n_need = self.n_blocks * self.block_size
            if n_samp < n_need:
                reps = math.ceil(n_need / n_samp)
                x_cpu = x_cpu.repeat(reps, 1)
            idx = torch.randperm(len(x_cpu), generator=generator)[:n_need]
            picked = x_cpu[idx].view(self.n_blocks, self.block_size, self.d_model)
            picked = picked + 0.05 * torch.randn(picked.shape, generator=generator)
            raw = picked.transpose(1, 2).contiguous()

        Q = retract_grassmannian_qr(raw).to(dev)
        self.D.data.copy_(Q)
        scale = 1.0 / math.sqrt(max(self.k_blocks, 1))
        self.W_enc.data.copy_(
            scale * self.D.data.transpose(1, 2).reshape(self.n_blocks * self.block_size, self.d_model)
        )
        self.b_enc.data.zero_()
        self.b_dec.data.zero_()
        self.tokens_since_fired.zero_()

    @torch.no_grad()
    def retract_(self) -> None:
        self.D.data.copy_(retract_grassmannian(self.D.data))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (z_sparse, u_dense, r_norms, top_idx)."""
        B = x.shape[0]
        x_c = x - self.b_dec
        u = F.linear(x_c, self.W_enc).view(B, self.n_blocks, self.block_size) + self.b_enc
        r = torch.sqrt((u * u).sum(dim=-1) + 1e-8)
        _, top_idx = torch.topk(r, k=self.k_blocks, dim=-1)
        mask = torch.zeros_like(r).scatter_(1, top_idx, 1.0)
        z = u * mask.unsqueeze(-1)
        return z, u, r, top_idx

    def project_block(self, x: torch.Tensor, block_id: int) -> torch.Tensor:
        """Exact orthogonal projection D_g^T (x - b_dec) onto orthonormal block g."""
        return (x - self.b_dec) @ self.D[block_id]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        B = z.shape[0]
        D_flat = self.D.transpose(1, 2).reshape(
            self.n_blocks * self.block_size, self.d_model
        )
        return z.reshape(B, self.n_blocks * self.block_size) @ D_flat + self.b_dec

    def forward(
        self, x: torch.Tensor, *, update_dead: bool = False
    ) -> dict[str, torch.Tensor]:
        B = x.shape[0]
        z, u, r, top_idx = self.encode(x)
        D_flat = self.D.transpose(1, 2).reshape(
            self.n_blocks * self.block_size, self.d_model
        )
        x_hat = z.reshape(B, self.n_blocks * self.block_size) @ D_flat + self.b_dec

        loss_main = (x - x_hat).pow(2).sum(dim=-1).mean()

        if update_dead:
            with torch.no_grad():
                fired = torch.zeros(self.n_blocks, device=x.device, dtype=torch.bool)
                fired.scatter_(0, top_idx.reshape(-1), True)
                self.tokens_since_fired = torch.where(
                    fired,
                    torch.zeros_like(self.tokens_since_fired),
                    self.tokens_since_fired + B,
                )

        dead_mask = self.tokens_since_fired >= self.dead_window
        n_dead = int(dead_mask.sum().item())
        if n_dead > 0 and self.k_aux > 0:
            k_a = min(self.k_aux, n_dead)
            r_dead = r.masked_fill(~dead_mask.unsqueeze(0), -1.0)
            _, aux_idx = torch.topk(r_dead, k=k_a, dim=-1)
            aux_mask = torch.zeros_like(r).scatter_(1, aux_idx, 1.0)
            aux_mask = aux_mask * dead_mask.unsqueeze(0).to(r.dtype)
            z_aux = u * aux_mask.unsqueeze(-1)
            e = x - x_hat.detach()
            e_hat_aux = z_aux.reshape(B, self.n_blocks * self.block_size) @ D_flat
            loss_aux = (e - e_hat_aux).pow(2).sum(dim=-1).mean()
        else:
            loss_aux = torch.zeros((), device=x.device, dtype=x.dtype)

        loss = loss_main + self.aux_alpha * loss_aux
        return {
            "x_hat": x_hat,
            "z": z,
            "r": r,
            "top_idx": top_idx,
            "loss": loss,
            "loss_main": loss_main,
            "loss_aux": loss_aux,
            "n_dead": torch.tensor(n_dead, device=x.device),
        }


class ScalarTopKSAE(nn.Module):
    """Exact 1D Top-K SAE counterpart (M=2048 unit atoms, k=24 active scalars, AuxK=64)."""

    def __init__(
        self,
        d_model: int,
        n_atoms: int = 2048,
        k_scalar: int = 24,
        k_aux: int = 64,
        aux_alpha: float = 1.0 / 32.0,
        dead_window: int = 4096,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_atoms = int(n_atoms)
        self.k_scalar = int(k_scalar)
        self.k_aux = int(k_aux)
        self.aux_alpha = float(aux_alpha)
        self.dead_window = int(dead_window)

        self.W_enc = nn.Parameter(
            torch.empty(self.n_atoms, self.d_model, dtype=torch.float32)
        )
        self.b_enc = nn.Parameter(torch.zeros(self.n_atoms, dtype=torch.float32))
        self.D = nn.Parameter(
            torch.empty(self.n_atoms, self.d_model, dtype=torch.float32)
        )
        self.b_dec = nn.Parameter(torch.zeros(self.d_model, dtype=torch.float32))
        self.register_buffer(
            "tokens_since_fired", torch.zeros(self.n_atoms, dtype=torch.long)
        )
        self._init_random()

    def _init_random(self) -> None:
        with torch.no_grad():
            raw = torch.randn(self.n_atoms, self.d_model, dtype=torch.float32)
            raw = F.normalize(raw, dim=-1)
            self.D.data.copy_(raw)
            self.W_enc.data.copy_(raw)
            self.b_enc.data.zero_()
            self.b_dec.data.zero_()

    @torch.no_grad()
    def init_from_data(self, x_sample: torch.Tensor, generator: torch.Generator | None = None) -> None:
        dev = self.D.device
        x_cpu = x_sample.detach().to("cpu", dtype=torch.float32)
        if len(x_cpu) < self.n_atoms:
            reps = math.ceil(self.n_atoms / len(x_cpu))
            x_cpu = x_cpu.repeat(reps, 1)
        idx = torch.randperm(len(x_cpu), generator=generator)[: self.n_atoms]
        picked = x_cpu[idx] + 0.05 * torch.randn((self.n_atoms, self.d_model), generator=generator)
        unit = F.normalize(picked, dim=-1).to(dev)
        self.D.data.copy_(unit)
        self.W_enc.data.copy_(unit)
        self.b_enc.data.zero_()
        self.b_dec.data.zero_()
        self.tokens_since_fired.zero_()

    @torch.no_grad()
    def retract_(self) -> None:
        self.D.data.div_(self.D.data.norm(dim=-1, keepdim=True).clamp_min(1e-8))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_c = x - self.b_dec
        u = F.relu(F.linear(x_c, self.W_enc, self.b_enc))
        _, top_idx = torch.topk(u, k=self.k_scalar, dim=-1)
        z = torch.zeros_like(u).scatter_(1, top_idx, u.gather(1, top_idx))
        return z, u, top_idx

    def forward(
        self, x: torch.Tensor, *, update_dead: bool = False
    ) -> dict[str, torch.Tensor]:
        B = x.shape[0]
        z, u, top_idx = self.encode(x)
        x_hat = z @ self.D + self.b_dec
        loss_main = (x - x_hat).pow(2).sum(dim=-1).mean()

        if update_dead:
            with torch.no_grad():
                fired = torch.zeros(self.n_atoms, device=x.device, dtype=torch.bool)
                active_mask = z > 0
                fired = active_mask.any(dim=0)
                self.tokens_since_fired = torch.where(
                    fired,
                    torch.zeros_like(self.tokens_since_fired),
                    self.tokens_since_fired + B,
                )

        dead_mask = self.tokens_since_fired >= self.dead_window
        n_dead = int(dead_mask.sum().item())
        if n_dead > 0 and self.k_aux > 0:
            k_a = min(self.k_aux, n_dead)
            u_dead = u.masked_fill(~dead_mask.unsqueeze(0), -1.0)
            _, aux_idx = torch.topk(u_dead, k=k_a, dim=-1)
            z_aux = torch.zeros_like(u).scatter_(1, aux_idx, u.gather(1, aux_idx))
            z_aux = z_aux * dead_mask.unsqueeze(0).to(u.dtype)
            e = x - x_hat.detach()
            e_hat_aux = z_aux @ self.D
            loss_aux = (e - e_hat_aux).pow(2).sum(dim=-1).mean()
        else:
            loss_aux = torch.zeros((), device=x.device, dtype=x.dtype)

        loss = loss_main + self.aux_alpha * loss_aux
        return {
            "x_hat": x_hat,
            "z": z,
            "top_idx": top_idx,
            "loss": loss,
            "loss_main": loss_main,
            "loss_aux": loss_aux,
            "n_dead": torch.tensor(n_dead, device=x.device),
        }


def compute_train_standardization(
    act_mmap: np.ndarray, train_indices: np.ndarray, chunk_size: int = 16384
) -> tuple[np.ndarray, float]:
    """Compute exact train mean mu and mean Euclidean radius rho in float32 without RAM bloat."""
    d_model = act_mmap.shape[1]
    n_train = len(train_indices)
    acc = np.zeros(d_model, dtype=np.float64)
    for i in range(0, n_train, chunk_size):
        chunk = act_mmap[train_indices[i : i + chunk_size]].astype(np.float64)
        acc += chunk.sum(axis=0)
    mu = (acc / n_train).astype(np.float32)

    norm_sum = 0.0
    for i in range(0, n_train, chunk_size):
        chunk = act_mmap[train_indices[i : i + chunk_size]].astype(np.float32) - mu
        norm_sum += float(np.linalg.norm(chunk, axis=-1).sum(dtype=np.float64))
    rho = float(norm_sum / n_train)
    return mu, max(rho, 1e-6)


@torch.no_grad()
def evaluate_featurizer(
    model: nn.Module,
    act_f16: np.ndarray,
    indices: np.ndarray,
    mu_t: torch.Tensor,
    rho: float,
    device: torch.device,
    batch_size: int = 2048,
) -> dict[str, Any]:
    """Compute FVE, L0 active scalars, live unit fraction, and max orth error."""
    model.eval()
    is_bsf = isinstance(model, GrassmannianBSF)
    n_units = model.n_blocks if is_bsf else model.n_atoms
    fired_counts = torch.zeros(n_units, device=device, dtype=torch.long)

    # First pass for mean of standardized eval data
    n_tot = len(indices)
    x_sum = torch.zeros(mu_t.shape, device=device, dtype=torch.float32)
    sse = 0.0
    l0_sum = 0.0
    for i in range(0, n_tot, batch_size):
        idx = indices[i : i + batch_size]
        x = (
            torch.from_numpy(np.array(act_f16[idx], dtype=np.float16))
            .to(device=device, dtype=torch.float32)
            .sub_(mu_t)
            .div_(rho)
        )
        x_sum += x.sum(dim=0)
        out = model(x, update_dead=False)
        sse += float((x - out["x_hat"]).pow(2).sum().item())
        if is_bsf:
            z = out["z"]
            active_blocks = (z.abs().sum(dim=-1) > 0)
            fired_counts += active_blocks.sum(dim=0).long()
            l0_sum += float((active_blocks.sum(dim=-1) * model.block_size).sum().item())
        else:
            z = out["z"]
            active_atoms = z > 0
            fired_counts += active_atoms.sum(dim=0).long()
            l0_sum += float(active_atoms.sum().item())

    x_mean = x_sum / max(n_tot, 1)
    sst = 0.0
    for i in range(0, n_tot, batch_size):
        idx = indices[i : i + batch_size]
        x = (
            torch.from_numpy(np.array(act_f16[idx], dtype=np.float16))
            .to(device=device, dtype=torch.float32)
            .sub_(mu_t)
            .div_(rho)
        )
        sst += float((x - x_mean).pow(2).sum().item())

    fve = 1.0 - sse / max(sst, 1e-8)
    live_units = int((fired_counts > 0).sum().item())
    live_frac = live_units / n_units
    l0_mean = l0_sum / max(n_tot, 1)

    if is_bsf:
        eye = torch.eye(model.block_size, device=device, dtype=torch.float32)
        orth_err = float(
            (model.D.transpose(-1, -2) @ model.D - eye).abs().max().item()
        )
    else:
        orth_err = float(
            (model.D.norm(dim=-1) - 1.0).abs().max().item()
        )

    return {
        "fve": round(float(fve), 5),
        "l0_scalars": round(float(l0_mean), 3),
        "n_units": int(n_units),
        "live_units": live_units,
        "live_fraction": round(float(live_frac), 5),
        "max_orth_error": float(orth_err),
    }


def _train_one(
    name: str,
    model: nn.Module,
    train_act_f16: np.ndarray,
    val_act_f16: np.ndarray,
    mu_t: torch.Tensor,
    rho: float,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    n_train = len(train_act_f16)
    steps_per_epoch = max(1, (n_train + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch

    is_bsf = isinstance(model, GrassmannianBSF)
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for n, p in model.named_parameters() if n != "D"],
                "lr": lr,
                "weight_decay": weight_decay,
            },
            {
                "params": [model.D],
                "lr": lr,
                "weight_decay": 0.0,
            },
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=total_steps, eta_min=lr * 0.1
    )

    rng = np.random.default_rng(seed)
    t0 = time.monotonic()
    history: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_train)
        ep_loss = 0.0
        ep_main = 0.0
        ep_aux = 0.0
        n_batches = 0
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            x = (
                torch.from_numpy(train_act_f16[idx])
                .to(device=device, dtype=torch.float32)
                .sub_(mu_t)
                .div_(rho)
            )
            opt.zero_grad(set_to_none=True)
            out = model(x, update_dead=True)
            out["loss"].backward()
            # Project decoder gradient onto exact Riemannian tangent space (Grassmannian horizontal for BSF, Sphere for SAE)
            if model.D.grad is not None:
                if is_bsf:
                    DtG = model.D.data.transpose(-1, -2) @ model.D.grad
                    model.D.grad.sub_(model.D.data @ DtG)
                else:
                    radial = (model.D.data * model.D.grad).sum(dim=-1, keepdim=True)
                    model.D.grad.sub_(radial * model.D.data)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.retract_()
            sched.step()

            ep_loss += float(out["loss"].item())
            ep_main += float(out["loss_main"].item())
            ep_aux += float(out["loss_aux"].item())
            n_batches += 1

        if ep in (1, epochs // 2, epochs) or ep % 10 == 0:
            val_idx = np.arange(len(val_act_f16), dtype=np.int64)
            val_stats = evaluate_featurizer(
                model, val_act_f16, val_idx, mu_t, rho, device, batch_size=batch_size
            )
            rec = {
                "epoch": ep,
                "train_loss": round(ep_loss / max(n_batches, 1), 5),
                "train_main": round(ep_main / max(n_batches, 1), 5),
                "train_aux": round(ep_aux / max(n_batches, 1), 5),
                "val_fve": val_stats["fve"],
                "val_live_fraction": val_stats["live_fraction"],
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
            history.append(rec)
            print(
                f"[train:{name}] ep {ep:2d}/{epochs} | loss={rec['train_loss']:.4f} "
                f"| val_fve={rec['val_fve']:.4f} | live={rec['val_live_fraction']*100:.1f}% "
                f"| {rec['elapsed_s']:.1f}s",
                flush=True,
            )

    train_idx = np.arange(len(train_act_f16), dtype=np.int64)
    val_idx = np.arange(len(val_act_f16), dtype=np.int64)
    train_eval = evaluate_featurizer(
        model, train_act_f16, train_idx, mu_t, rho, device, batch_size=batch_size
    )
    val_eval = evaluate_featurizer(
        model, val_act_f16, val_idx, mu_t, rho, device, batch_size=batch_size
    )
    return {
        "train": train_eval,
        "val": val_eval,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "history": history,
    }


def load_trained_featurizers(
    out_dir: Path, device: torch.device | str = "cpu"
) -> tuple[GrassmannianBSF, ScalarTopKSAE, np.ndarray, float]:
    """Load saved GrassmannianBSF, ScalarTopKSAE, mu_train, and rho_train."""
    ckpt = torch.load(out_dir / "featurizers.pt", map_location=device, weights_only=False)
    bcfg = ckpt["bsf_config"]
    scfg = ckpt["sae_config"]
    bsf = GrassmannianBSF(**bcfg).to(device)
    bsf.load_state_dict(ckpt["bsf_state"])
    bsf.eval()

    sae = ScalarTopKSAE(**scfg).to(device)
    sae.load_state_dict(ckpt["sae_state"])
    sae.eval()

    mu = np.asarray(ckpt["mu_train"], dtype=np.float32)
    rho = float(ckpt["rho_train"])
    return bsf, sae, mu, rho


def run_train_featurizers(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Phase 2: Train GrassmannianBSF and matched ScalarTopKSAE on cached activations (no LLM in RAM)."""
    out = Path(cfg["out"])
    summary_path = out / "featurizer_training.json"
    ckpt_path = out / "featurizers.pt"
    if summary_path.exists() and ckpt_path.exists() and not force:
        return read_json(summary_path)

    act_dir = out / "activations"
    act_mmap = np.load(act_dir / "activations.npy", mmap_mode="r")
    meta = np.load(act_dir / "metadata.npz")
    split = meta["split"]
    train_idx = np.flatnonzero(split == 0)
    val_idx = np.flatnonzero(split == 1)
    d_model = int(act_mmap.shape[1])

    fcfg = cfg["featurizer"]
    seed = int(cfg.get("seed", 42))
    seed_all(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    mem_limit = int(cfg.get("train_memory_limit_bytes", 3_500_000_000))

    from threadpoolctl import threadpool_limits

    with (
        threadpool_limits(2),
        PhaseMemoryProfiler(out / "profile_phase2_train.json", limit_bytes=mem_limit) as prof,
    ):
        mu_np, rho = compute_train_standardization(act_mmap, train_idx)
        mu_t = torch.from_numpy(mu_np).to(device=device, dtype=torch.float32)

        # Materialize compact float16 train/val slices in CPU RAM (~400 MB on 4B) and release mmap
        train_f16 = np.array(act_mmap[train_idx], dtype=np.float16)
        val_f16 = np.array(act_mmap[val_idx], dtype=np.float16)
        del act_mmap
        gc.collect()

        # Sample standardized vectors for unsupervised Broad-Domain Centered-PCA initialization
        init_rng = np.random.default_rng(seed)
        sample_n = min(len(train_f16), 6144)
        s_idx = init_rng.choice(len(train_f16), size=sample_n, replace=False)
        x_init = torch.from_numpy((train_f16[s_idx].astype(np.float32) - mu_np) / rho)

        bsf_cfg = {
            "d_model": d_model,
            "n_blocks": int(fcfg["n_blocks"]),
            "block_size": int(fcfg["block_size"]),
            "k_blocks": int(fcfg["k_blocks"]),
            "k_aux": int(fcfg["k_aux_blocks"]),
            "aux_alpha": float(fcfg["aux_alpha"]),
            "dead_window": int(fcfg["dead_window"]),
        }
        sae_cfg = {
            "d_model": d_model,
            "n_atoms": int(fcfg["n_atoms"]),
            "k_scalar": int(fcfg["k_scalar"]),
            "k_aux": int(fcfg["k_aux_atoms"]),
            "aux_alpha": float(fcfg["aux_alpha"]),
            "dead_window": int(fcfg["dead_window"]),
        }

        gen = torch.Generator().manual_seed(seed)
        bsf = GrassmannianBSF(**bsf_cfg).to(device)
        bsf.init_from_data(x_init, generator=gen)

        bsf_res = _train_one(
            "GrassmannianBSF",
            bsf,
            train_f16,
            val_f16,
            mu_t,
            rho,
            epochs=int(fcfg["epochs"]),
            batch_size=int(fcfg["batch_size"]),
            lr=float(fcfg["lr"]),
            weight_decay=float(fcfg.get("weight_decay", 1e-4)),
            seed=seed,
            device=device,
        )

        # Train exact matched 1D ScalarTopKSAE on the identical batches and schedule
        gen_sae = torch.Generator().manual_seed(seed)
        sae = ScalarTopKSAE(**sae_cfg).to(device)
        sae.init_from_data(x_init, generator=gen_sae)
        del x_init
        gc.collect()

        sae_res = _train_one(
            "ScalarTopKSAE",
            sae,
            train_f16,
            val_f16,
            mu_t,
            rho,
            epochs=int(fcfg["epochs"]),
            batch_size=int(fcfg["batch_size"]),
            lr=float(fcfg["lr"]),
            weight_decay=float(fcfg.get("weight_decay", 1e-4)),
            seed=seed,
            device=device,
        )

        torch.save(
            {
                "bsf_config": bsf_cfg,
                "sae_config": sae_cfg,
                "bsf_state": {k: v.detach().cpu() for k, v in bsf.state_dict().items()},
                "sae_state": {k: v.detach().cpu() for k, v in sae.state_dict().items()},
                "mu_train": mu_np,
                "rho_train": float(rho),
            },
            ckpt_path,
        )

        del train_f16, val_f16, bsf, sae, mu_t
        gc.collect()
        cleanup()

    summary = {
        "d_model": d_model,
        "n_train_tokens": int(len(train_idx)),
        "n_val_tokens": int(len(val_idx)),
        "rho_train": round(float(rho), 5),
        "bsf": bsf_res,
        "sae": sae_res,
        "memory_profile": prof.report("complete"),
    }
    save_json(summary_path, summary)
    return summary
