"""
Train LILA-style EMG teleop model (see teleop_model.LilaTeleopModel).

Data: preprocessed/preprocessed.npz + preprocessed_meta.json from preprocessing.py

New additions over base train_teleop.py:
  - GestureCenterLoss in Stage 1 (organizes latent space for Stage 2)
  - EMG augmentation in Stage 2 (noise, amplitude, time shift, channel dropout)
  - Training plots saved after each stage (loss curve, latent scatter, per-gesture error)
  - gesture_id passed through dataset for center loss + plots
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from teleop_model import LilaTeleopModel

ROOT = Path(__file__).resolve().parent
DEFAULT_PREPROCESSED_DIR = ROOT / "preprocessed"
NPZ_NAME  = "preprocessed.npz"
META_NAME = "preprocessed_meta.json"


# ─── Seeding ──────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─── Session discovery helpers (used by normalize_semg_sessions.py) ──────────

import re as _re

GESTURES_ORDER = ("grasp", "index_pick", "press", "single_finger", "spray")

def discover_session_dirs(sessions_root: Path) -> list[Path]:
    """Return sorted list of subdirectories in sessions_root."""
    return sorted(d for d in sessions_root.iterdir() if d.is_dir())


def group_sessions_by_gesture(session_dirs: list[Path]) -> dict[str, list[Path]]:
    """Group session dirs by gesture name parsed from folder stem (gesture_N)."""
    from collections import defaultdict
    groups: dict[str, list[Path]] = defaultdict(list)
    for d in session_dirs:
        m = _re.match(r"^(.+)_(\d+)$", d.name)
        if m:
            groups[m.group(1)].append(d)
    return dict(groups)


def split_train_val_test(
    grouped: dict[str, list[Path]],
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 0,
) -> tuple[set[str], set[str], set[str]]:
    """
    Per-gesture stratified split into train/val/test by session folder name.
    Returns three sets of stem strings.
    """
    rng = np.random.default_rng(seed)
    train_stems: set[str] = set()
    val_stems:   set[str] = set()
    test_stems:  set[str] = set()
    for gesture, dirs in grouped.items():
        stems = [d.name for d in sorted(dirs)]
        rng.shuffle(stems)
        n      = len(stems)
        n_test = max(1, int(round(n * test_fraction)))
        n_val  = max(1, int(round(n * val_fraction)))
        test_stems.update(stems[:n_test])
        val_stems.update(stems[n_test:n_test + n_val])
        train_stems.update(stems[n_test + n_val:])
    return train_stems, val_stems, test_stems


# ─── Meta ─────────────────────────────────────────────────────────────────────

def load_meta(preprocessed_dir: Path) -> dict:
    with (preprocessed_dir / META_NAME).open(encoding="utf-8") as f:
        return json.load(f)


# ─── Session-stratified split ─────────────────────────────────────────────────

def recording_key(gesture_id: np.ndarray, session: np.ndarray, idx: int) -> int:
    return int(gesture_id[idx]) * 10_000 + int(session[idx])


def train_val_indices_by_recording(
    gesture_id: np.ndarray,
    session: np.ndarray,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out whole (gesture, session) groups so adjacent frames don't leak."""
    n    = gesture_id.shape[0]
    keys = np.array([recording_key(gesture_id, session, i) for i in range(n)], dtype=np.int64)
    unique = np.unique(keys)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_val    = max(1, int(round(len(unique) * val_fraction)))
    val_keys = set(unique[:n_val].tolist())
    mask_val = np.array([k in val_keys for k in keys], dtype=bool)
    idx_all  = np.arange(n, dtype=np.int64)
    return idx_all[~mask_val], idx_all[mask_val]


# ─── Normalization ────────────────────────────────────────────────────────────

class NormStats:
    def __init__(self, mean: torch.Tensor, std: torch.Tensor, names: tuple[str, ...]):
        self.mean  = mean
        self.std   = std
        self.names = names

    def to(self, device: torch.device) -> NormStats:
        return NormStats(self.mean.to(device), self.std.to(device), self.names)

    def state_dict(self) -> dict:
        return {"mean": self.mean.cpu(), "std": self.std.cpu(), "names": self.names}

    @classmethod
    def from_state_dict(cls, d: dict) -> NormStats:
        return cls(d["mean"], d["std"], tuple(d["names"]))


def compute_norm_stats(
    z: dict[str, np.ndarray],
    train_idx: np.ndarray,
    fields: tuple[str, ...],
) -> dict[str, NormStats]:
    out: dict[str, NormStats] = {}
    for name in fields:
        arr  = np.asarray(z[name][train_idx], dtype=np.float64)
        mean = torch.from_numpy(arr.mean(axis=0)).float()
        std  = torch.from_numpy(arr.std(axis=0)).float()
        std  = torch.clamp(std, min=1e-6)
        out[name] = NormStats(mean, std, (name,))
    return out


# ─── Dataset ──────────────────────────────────────────────────────────────────

class TeleopNpzDataset(Dataset):
    """Index into in-memory arrays from preprocessed.npz."""

    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        indices: np.ndarray | None,
        norm: dict[str, NormStats] | None,
        device_for_norm: str = "cpu",
    ):
        self.arrays  = arrays
        self.indices = indices if indices is not None else np.arange(arrays["hand_state"].shape[0])
        self.norm    = norm
        self.dev     = torch.device(device_for_norm)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def _norm(self, name: str, x: torch.Tensor) -> torch.Tensor:
        if self.norm is None or name not in self.norm:
            return x
        st = self.norm[name]
        return (x.to(self.dev) - st.mean.to(self.dev)) / st.std.to(self.dev)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        idx = int(self.indices[i])
        emg  = torch.from_numpy(self.arrays["emg_window"][idx].astype(np.float32, copy=False))
        s    = torch.from_numpy(self.arrays["hand_state"][idx].astype(np.float32, copy=False))
        v    = torch.from_numpy(self.arrays["hand_velocity"][idx].astype(np.float32, copy=False))
        lang = torch.from_numpy(self.arrays["language_embedding"][idx].astype(np.float32, copy=False))
        gid  = torch.tensor(int(self.arrays["gesture_id"][idx]), dtype=torch.long)
        return {
            "emg_window":         self._norm("emg_window", emg),
            "hand_state":         self._norm("hand_state", s),
            "hand_velocity":      self._norm("hand_velocity", v),
            "language_embedding": lang,
            "gesture_id":         gid,
        }


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {k: torch.stack([b[k] for b in batch], dim=0) for k in batch[0]}


# ─── EMG Augmentation ─────────────────────────────────────────────────────────

def augment_emg(emg: torch.Tensor, train: bool = True) -> torch.Tensor:
    """
    EMG-specific augmentations (training only). emg: (B, 320) normalized.
    1. Gaussian noise
    2. Amplitude scaling [0.8, 1.2]
    3. Time shift ±3 timesteps
    4. Channel dropout (1 channel, p=0.3)
    """
    if not train:
        return emg

    B = emg.shape[0]
    # Reshape to (B, 8, 40) for channel/time ops
    e = emg.reshape(B, 8, 40).clone()

    # Gaussian noise
    e = e + 0.05 * torch.randn_like(e)

    # Amplitude scaling
    scale = 0.8 + 0.4 * torch.rand(B, 1, 1, device=e.device)
    e = e * scale

    # Time shift ±3 per sample
    for i in range(B):
        shift = torch.randint(-3, 4, (1,)).item()
        e[i]  = torch.roll(e[i], int(shift), dims=-1)

    # Channel dropout p=0.3
    if torch.rand(1).item() < 0.3:
        ch = torch.randint(0, 8, (B,))
        for i in range(B):
            e[i, ch[i], :] = 0.0

    return e.reshape(B, 320)


# ─── Checkpoint ───────────────────────────────────────────────────────────────

def save_checkpoint(path: Path, model: LilaTeleopModel,
                    optimizer: torch.optim.Optimizer | None,
                    stage: int, epoch: int, meta_train: dict,
                    norm_state: dict | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model":      model.state_dict(),
        "optimizer":  optimizer.state_dict() if optimizer else None,
        "stage":      stage,
        "epoch":      epoch,
        "meta_train": meta_train,
        "norm":       norm_state,
    }, path)


def load_model_checkpoint(path: Path, model: LilaTeleopModel) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    return ckpt


def freeze_module(m: nn.Module, frozen: bool) -> None:
    for p in m.parameters():
        p.requires_grad_(not frozen)


# ─── Epoch runners ────────────────────────────────────────────────────────────

def run_epoch_stage1(
    model: LilaTeleopModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    train: bool,
    center_loss_weight: float = 0.1,
) -> float:
    model.encoder.train(train)
    model.decoder.train(train)
    model.center_loss.train(train)
    total, n = 0.0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            s    = batch["hand_state"].to(device)
            v    = batch["hand_velocity"].to(device)
            lang = batch["language_embedding"].to(device)
            gid  = batch["gesture_id"].to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            z     = model.encode_action(s, v)
            v_hat = model.decode(s, z, lang)
            loss  = F.mse_loss(v_hat, v)
            # Center loss: organize latent space by gesture
            loss  = loss + center_loss_weight * model.gesture_center_loss(z, gid)
            if train:
                loss.backward()
                optimizer.step()
            total += float(loss.item()) * s.shape[0]
            n     += s.shape[0]
    return total / max(n, 1)


def run_epoch_stage2(
    model: LilaTeleopModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    train: bool,
) -> float:
    model.encoder.eval()
    model.decoder.eval()
    model.emg.train(train)
    total, n = 0.0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            s    = batch["hand_state"].to(device)
            v    = batch["hand_velocity"].to(device)
            emg  = batch["emg_window"].to(device)
            lang = batch["language_embedding"].to(device)
            # Augment EMG during training
            emg_aug  = augment_emg(emg, train=train)
            emg_lang = lang if model.emg.lang_proj is not None else None
            with torch.no_grad():
                z_star = model.encode_action(s, v)
            if train:
                optimizer.zero_grad(set_to_none=True)
            z_emg = model.emg_to_latent(emg_aug, emg_lang)
            loss  = F.mse_loss(z_emg, z_star)
            if train:
                loss.backward()
                optimizer.step()
            total += float(loss.item()) * s.shape[0]
            n     += s.shape[0]
    return total / max(n, 1)


def run_epoch_stage3(
    model: LilaTeleopModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    train: bool,
) -> float:
    model.encoder.eval()
    model.emg.train(train)
    model.decoder.train(train)
    total, n = 0.0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            s    = batch["hand_state"].to(device)
            v    = batch["hand_velocity"].to(device)
            emg  = batch["emg_window"].to(device)
            lang = batch["language_embedding"].to(device)
            emg_aug  = augment_emg(emg, train=train)
            emg_lang = lang if model.emg.lang_proj is not None else None
            if train:
                optimizer.zero_grad(set_to_none=True)
            z     = model.emg_to_latent(emg_aug, emg_lang)
            v_hat = model.decode(s, z, lang)
            loss  = F.mse_loss(v_hat, v)
            if train:
                loss.backward()
                optimizer.step()
            total += float(loss.item()) * s.shape[0]
            n     += s.shape[0]
    return total / max(n, 1)


# ─── Plots ────────────────────────────────────────────────────────────────────

GESTURE_COLORS = plt.cm.tab10(np.linspace(0, 0.5, 5))


def save_plots(train_losses: list[float], val_losses: list[float],
               stage: int, run_dir: Path, model: LilaTeleopModel,
               val_loader: DataLoader, device: torch.device,
               gesture_names: list[str]) -> None:
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    # ── Loss curve ────────────────────────────────────────────────────────────
    epochs = range(1, len(train_losses) + 1)
    best_e = int(np.argmin(val_losses)) + 1
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, train_losses, label="Train", color="steelblue", linewidth=2)
    ax.plot(epochs, val_losses,   label="Val",   color="darkorange", linewidth=2)
    ax.axvline(best_e, color="green", linestyle="--", alpha=0.7,
               label=f"Best epoch {best_e} (val={min(val_losses):.4f})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    ax.set_title({1: "Stage 1 — Autoencoder (E_a + D)",
                  2: "Stage 2 — EMG Network (f_emg)",
                  3: "Stage 3 — End-to-End Fine-tune"}[stage])
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(plots_dir / "loss_curve.png", dpi=150); plt.close()
    print(f"  Saved: {plots_dir / 'loss_curve.png'}")

    # ── Latent scatter plots ──────────────────────────────────────────────────
    model.encoder.eval()
    if stage >= 2:
        model.emg.eval()

    enc_lats, emg_lats, gids = [], [], []
    with torch.no_grad():
        for batch in val_loader:
            s    = batch["hand_state"].to(device)
            v    = batch["hand_velocity"].to(device)
            emg  = batch["emg_window"].to(device)
            lang = batch["language_embedding"].to(device)
            gid  = batch["gesture_id"].numpy()
            enc_lats.append(model.encode_action(s, v).cpu().numpy())
            gids.append(gid)
            if stage >= 2:
                emg_lang = lang if model.emg.lang_proj is not None else None
                emg_lats.append(model.emg_to_latent(emg, emg_lang).cpu().numpy())

    enc_lats = np.concatenate(enc_lats)
    gids     = np.concatenate(gids)

    # Encoder latent scatter
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(gesture_names):
        mask = gids == i
        if mask.sum() == 0: continue
        ax.scatter(enc_lats[mask, 0], enc_lats[mask, 1],
                   label=name, color=GESTURE_COLORS[i], alpha=0.4, s=8, linewidths=0)
    ax.set_xlabel("Latent dim 1"); ax.set_ylabel("Latent dim 2")
    ax.set_title("ActionEncoder E_a — 2D Latent Space (val set)")
    ax.legend(markerscale=3, fontsize=9); ax.grid(True, alpha=0.2)
    plt.tight_layout()
    fig.savefig(plots_dir / "encoder_latent_space.png", dpi=150); plt.close()
    print(f"  Saved: {plots_dir / 'encoder_latent_space.png'}")

    if stage < 2 or not emg_lats:
        return

    emg_lats = np.concatenate(emg_lats)

    # EMG vs encoder side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, name in enumerate(gesture_names):
        mask = gids == i
        if mask.sum() == 0: continue
        axes[0].scatter(enc_lats[mask, 0], enc_lats[mask, 1],
                        color=GESTURE_COLORS[i], alpha=0.4, s=8, linewidths=0, label=name)
        axes[1].scatter(emg_lats[mask, 0], emg_lats[mask, 1],
                        color=GESTURE_COLORS[i], alpha=0.4, s=8, linewidths=0, label=name)
    axes[0].set_title("E_a (encoder) — target latents")
    axes[1].set_title("f_emg (EMG network) — predicted latents")
    for ax in axes:
        ax.set_xlabel("Latent dim 1"); ax.set_ylabel("Latent dim 2"); ax.grid(True, alpha=0.2)
    axes[1].legend(markerscale=3, fontsize=8)
    plt.suptitle("EMG Network Latent vs Encoder Target (val set, by gesture)")
    plt.tight_layout()
    fig.savefig(plots_dir / "emg_vs_encoder_latent.png", dpi=150); plt.close()
    print(f"  Saved: {plots_dir / 'emg_vs_encoder_latent.png'}")

    # Per-gesture latent error
    errors = np.linalg.norm(emg_lats - enc_lats, axis=1)
    means, stds, names = [], [], []
    for i, name in enumerate(gesture_names):
        mask = gids == i
        if mask.sum() == 0: continue
        means.append(errors[mask].mean())
        stds.append(errors[mask].std())
        names.append(name)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=stds, capsize=5,
           color=[GESTURE_COLORS[i] for i in range(len(names))], alpha=0.8, edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("L2 distance (EMG latent vs encoder latent)")
    ax.set_title("Per-Gesture Latent Matching Error")
    ax.grid(True, alpha=0.3, axis="y"); plt.tight_layout()
    fig.savefig(plots_dir / "per_gesture_latent_error.png", dpi=150); plt.close()
    print(f"  Saved: {plots_dir / 'per_gesture_latent_error.png'}")

    # Error distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(errors, bins=50, color="steelblue", alpha=0.8, edgecolor="white")
    ax.axvline(errors.mean(),   color="red",    linestyle="--", label=f"Mean={errors.mean():.4f}")
    ax.axvline(np.median(errors), color="orange", linestyle="--", label=f"Median={np.median(errors):.4f}")
    ax.set_xlabel("L2 distance"); ax.set_ylabel("Count")
    ax.set_title("Distribution of EMG Latent Matching Error")
    ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout()
    fig.savefig(plots_dir / "latent_error_distribution.png", dpi=150); plt.close()
    print(f"  Saved: {plots_dir / 'latent_error_distribution.png'}")


# ─── Build model ──────────────────────────────────────────────────────────────

def build_model(args: argparse.Namespace, synergy_dim: int,
                n_gestures: int,
                emg_use_language: bool = True) -> LilaTeleopModel:
    return LilaTeleopModel(
        synergy_dim=synergy_dim,
        latent_dim=args.latent_dim,
        emg_dim=args.emg_dim,
        language_dim=args.language_dim,
        hidden_dim=args.hidden_dim,
        encoder_hidden_layers=args.encoder_layers,
        emg_hidden_layers=args.emg_layers,
        decoder_film_layers=args.decoder_film_layers,
        decoder_use_language=not args.no_language,
        emg_use_language=emg_use_language,
        n_gestures=n_gestures,
    )


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train LILA-style EMG teleop model.")
    parser.add_argument("--preprocessed-dir", type=Path, default=DEFAULT_PREPROCESSED_DIR)
    parser.add_argument("--stage",   type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--resume",  type=Path, default=None,
                        help="Checkpoint to load (required for stages 2 and 3).")
    parser.add_argument("--epochs",       type=int,   default=100)
    parser.add_argument("--batch-size",   type=int,   default=512)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed",         type=int,   default=0)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--normalize",   action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out-dir",     type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--tag",         type=str, default="",
                        help="Subfolder suffix under out-dir (e.g. 'run2').")
    parser.add_argument("--center-loss-weight", type=float, default=0.1,
                        help="Weight for GestureCenterLoss in Stage 1.")
    parser.add_argument("--patience", type=int, default=20,
                        help="Early stopping patience (epochs without val improvement).")

    parser.add_argument("--latent-dim",         type=int, default=2)
    parser.add_argument("--emg-dim",            type=int, default=320)
    parser.add_argument("--language-dim",       type=int, default=768)
    parser.add_argument("--hidden-dim",         type=int, default=256)
    parser.add_argument("--encoder-layers",     type=int, default=2)
    parser.add_argument("--emg-layers",         type=int, default=2)
    parser.add_argument("--decoder-film-layers",type=int, default=2)
    parser.add_argument("--no-language", action="store_true",
                        help="Decoder without FiLM (ablation baseline).")
    parser.add_argument("--no-emg-language", action="store_true",
                        help="f_emg without language conditioning — forces EMG signal learning.")
    args = parser.parse_args()
    set_seed(args.seed)

    pre      = args.preprocessed_dir
    npz_path = pre / NPZ_NAME
    if not npz_path.is_file():
        print(f"Missing {npz_path}; run preprocessing.py first.", file=sys.stderr)
        sys.exit(1)

    meta        = load_meta(pre)
    synergy_dim = int(meta["n_synergy_components"])
    n_gestures  = len(meta["gestures"])
    gesture_names = meta["gestures"]

    print("Loading preprocessed.npz into RAM...", flush=True)
    zfile  = np.load(npz_path)
    arrays = {k: zfile[k] for k in zfile.files}
    zfile.close()
    print(f"  {arrays['hand_state'].shape[0]:,} samples, synergy_dim={synergy_dim}, "
          f"n_gestures={n_gestures}")

    gid  = np.asarray(arrays["gesture_id"])
    sess = np.asarray(arrays["session"])
    train_idx, val_idx = train_val_indices_by_recording(
        gid, sess, args.val_fraction, args.seed)
    print(f"  Train: {len(train_idx):,} | Val: {len(val_idx):,}")

    norm_stats = None
    if args.normalize:
        norm_stats = compute_norm_stats(
            arrays, train_idx, ("emg_window", "hand_state", "hand_velocity"))

    train_ds = TeleopNpzDataset(arrays, train_idx, norm_stats)
    val_ds   = TeleopNpzDataset(arrays, val_idx,   norm_stats)

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                     collate_fn=collate, pin_memory=args.device.startswith("cuda"))
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kw)

    device = torch.device(args.device)

    # For stages 2/3 resuming from a checkpoint, read saved args so architecture matches
    emg_use_language = not args.no_emg_language
    if args.stage >= 2 and args.resume is not None and args.resume.is_file():
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        saved_args = saved.get("meta_train", {}).get("args", {})
        # If resuming from stage 1, emg_use_language comes from current CLI args
        # If resuming from stage 2, respect what was saved
        if saved.get("stage", 1) >= 2:
            emg_use_language = not saved_args.get("no_emg_language", False)
            if emg_use_language != (not args.no_emg_language):
                print(f"  Note: overriding --no-emg-language to match checkpoint "
                      f"(emg_use_language={emg_use_language})")

    model = build_model(args, synergy_dim, n_gestures,
                        emg_use_language=emg_use_language).to(device)

    # Load checkpoint for stages 2/3
    if args.stage >= 2:
        if args.resume is None or not args.resume.is_file():
            print("Stage 2/3 requires --resume PATH to a stage 1/2 checkpoint.",
                  file=sys.stderr)
            sys.exit(1)
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        ckpt_stage = ckpt.get("stage", 1)

        if ckpt_stage < 2:
            # Stage 1 -> Stage 2: EMG network was never trained, load everything else
            state = {k: v for k, v in ckpt["model"].items()
                     if not k.startswith("emg.")}
            missing, unexpected = model.load_state_dict(state, strict=False)
            emg_missing = [k for k in missing if k.startswith("emg.")]
            other_missing = [k for k in missing if not k.startswith("emg.")]
            print(f"  Skipped emg.* weights (not trained in stage 1): "
                  f"{len(emg_missing)} keys")
            if other_missing:
                print(f"  Warning: missing non-emg keys: {other_missing}")
        else:
            # Stage 2 -> Stage 3: architecture must match exactly
            model.load_state_dict(ckpt["model"], strict=True)

        print(f"Loaded weights from {args.resume} "
              f"(stage {ckpt_stage}, epoch {ckpt.get('epoch')})")
    elif args.resume is not None and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        print(f"Warm start from {args.resume}")

    # Freeze / unfreeze per stage
    if args.stage == 1:
        freeze_module(model.encoder,      False)
        freeze_module(model.decoder,      False)
        freeze_module(model.emg,          False)
        freeze_module(model.center_loss,  False)
        params = (list(model.encoder.parameters()) +
                  list(model.decoder.parameters()) +
                  list(model.center_loss.parameters()))
        lr = args.lr
    elif args.stage == 2:
        freeze_module(model.encoder,     True)
        freeze_module(model.decoder,     True)
        freeze_module(model.emg,         False)
        freeze_module(model.center_loss, True)
        params = list(model.emg.parameters())
        lr = args.lr
    else:  # stage 3
        freeze_module(model.encoder,     True)
        freeze_module(model.decoder,     False)
        freeze_module(model.emg,         False)
        freeze_module(model.center_loss, True)
        params = list(model.emg.parameters()) + list(model.decoder.parameters())
        lr = args.lr * 0.1   # conservative for fine-tune

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    tag     = f"_{args.tag}" if args.tag else ""
    run_dir = args.out_dir / f"stage{args.stage}{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)

    norm_state = {k: v.state_dict() for k, v in norm_stats.items()} if norm_stats else None
    meta_train = {
        "synergy_dim": synergy_dim, "stage": args.stage,
        "train_samples": int(train_idx.shape[0]),
        "val_samples":   int(val_idx.shape[0]),
        "args": vars(args),
    }

    best_val      = float("inf")
    patience_ctr  = 0
    train_losses: list[float] = []
    val_losses:   list[float] = []
    t0 = time.perf_counter()

    print(f"\nTraining Stage {args.stage} for up to {args.epochs} epochs "
          f"(patience={args.patience})...\n")

    for epoch in range(1, args.epochs + 1):
        if args.stage == 1:
            tr = run_epoch_stage1(model, train_loader, optimizer, device,
                                  train=True, center_loss_weight=args.center_loss_weight)
            va = run_epoch_stage1(model, val_loader,   optimizer, device,
                                  train=False, center_loss_weight=args.center_loss_weight)
        elif args.stage == 2:
            tr = run_epoch_stage2(model, train_loader, optimizer, device, train=True)
            va = run_epoch_stage2(model, val_loader,   optimizer, device, train=False)
        else:
            tr = run_epoch_stage3(model, train_loader, optimizer, device, train=True)
            va = run_epoch_stage3(model, val_loader,   optimizer, device, train=False)

        scheduler.step()
        train_losses.append(tr)
        val_losses.append(va)

        is_best = va < best_val
        marker  = " ← best" if is_best else ""
        print(f"epoch {epoch:03d}  train {tr:.6f}  val {va:.6f}{marker}")

        if is_best:
            best_val     = va
            patience_ctr = 0
            save_checkpoint(run_dir / "best.pt", model, optimizer,
                            args.stage, epoch, meta_train, norm_state)
        else:
            patience_ctr += 1

        # Save every epoch (matches Kaiwenu's original behaviour)
        save_checkpoint(run_dir / f"epoch_{epoch:03d}.pt", model, optimizer,
                        args.stage, epoch, meta_train, norm_state)

        if patience_ctr >= args.patience:
            print(f"\nEarly stopping at epoch {epoch} "
                  f"(no improvement for {args.patience} epochs).")
            break

    dt = time.perf_counter() - t0
    print(f"\nDone stage {args.stage} in {dt:.1f}s. "
          f"Best val loss {best_val:.6f}. Artifacts in {run_dir}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\nGenerating plots...")
    load_model_checkpoint(run_dir / "best.pt", model)
    save_plots(train_losses, val_losses, args.stage, run_dir,
               model, val_loader, device, gesture_names)


if __name__ == "__main__":
    main()