"""
diagnose_emg_language.py
────────────────────────
Tests whether f_emg is driven by EMG signal or language embedding shortcut.

Two diagnostics:

1. WRONG LABEL TEST: Run inference with shuffled/wrong language labels.
   If latent points move dramatically → network relies on language (bad).
   If latent points barely move → EMG is driving predictions (good).

2. NULL LANGUAGE TEST: Replace language embedding with zeros.
   Shows what f_emg produces with no language signal at all.

3. TRAJECTORY TEST: For one session, plot latent trajectory over time.
   Should show continuous path, not a single tight cluster.

Usage:
    python diagnose_emg_language.py \
        --checkpoint checkpoints/stage2/best.pt \
        --preprocessed-dir preprocessed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from teleop_model import LilaTeleopModel

PROJECT_ROOT = Path(__file__).resolve().parent
GESTURES = ("grasp", "index_pick", "press", "single_finger", "spray")
COLORS   = plt.cm.tab10(np.linspace(0, 0.5, len(GESTURES)))


def load_model(ckpt_path: Path, device: torch.device) -> LilaTeleopModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt["meta_train"]["args"]
    synergy_dim = ckpt["meta_train"]["synergy_dim"]

    # Read emg_use_language from saved args — critical for architecture match
    emg_use_language = not args.get("no_emg_language", False)

    model = LilaTeleopModel(
        synergy_dim=synergy_dim,
        latent_dim=args.get("latent_dim", 2),
        emg_dim=args.get("emg_dim", 320),
        language_dim=args.get("language_dim", 768),
        hidden_dim=args.get("hidden_dim", 256),
        decoder_use_language=not args.get("no_language", False),
        emg_use_language=emg_use_language,
        n_gestures=5,
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device)
    model.eval()

    norm = ckpt.get("norm", None)
    print(f"  emg_use_language={emg_use_language} "
          f"(loaded from checkpoint args)")
    return model, norm, synergy_dim


def normalize(arr: np.ndarray, stats: dict, key: str) -> np.ndarray:
    if stats is None or key not in stats:
        return arr
    mean = stats[key]["mean"].numpy()
    std  = stats[key]["std"].numpy()
    return (arr - mean) / std


def load_data(pre_dir: Path, norm_stats: dict, max_samples: int = 5000):
    npz  = np.load(pre_dir / "preprocessed.npz")
    meta = json.load(open(pre_dir / "preprocessed_meta.json"))

    emg  = npz["emg_window"].astype(np.float32)
    lang = npz["language_embedding"].astype(np.float32)
    gid  = npz["gesture_id"].astype(np.int32)
    sess = npz["session"].astype(np.int32)

    # Normalize EMG
    emg = normalize(emg, norm_stats, "emg_window")

    # Subsample for speed
    idx = np.random.default_rng(42).choice(len(emg), min(max_samples, len(emg)), replace=False)
    return emg[idx], lang[idx], gid[idx], sess[idx], meta


def get_latents(model, emg, lang, device, batch_size=512):
    all_latents = []
    for i in range(0, len(emg), batch_size):
        e = torch.from_numpy(emg[i:i+batch_size]).to(device)
        l = torch.from_numpy(lang[i:i+batch_size]).to(device)
        with torch.no_grad():
            z = model.emg_to_latent(e, l)
        all_latents.append(z.cpu().numpy())
    return np.concatenate(all_latents)


def scatter_by_gesture(ax, latents, gids, gesture_names, title, alpha=0.4):
    for i, name in enumerate(gesture_names):
        mask = gids == i
        if mask.sum() == 0:
            continue
        ax.scatter(latents[mask, 0], latents[mask, 1],
                   label=name, color=COLORS[i], alpha=alpha, s=8, linewidths=0)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Latent dim 1")
    ax.set_ylabel("Latent dim 2")
    ax.grid(True, alpha=0.2)
    ax.legend(markerscale=3, fontsize=8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",        type=Path, required=True)
    p.add_argument("--preprocessed-dir",  type=Path,
                   default=PROJECT_ROOT / "preprocessed")
    p.add_argument("--out-dir",           type=Path,
                   default=PROJECT_ROOT / "diagnostics")
    p.add_argument("--max-samples",       type=int, default=5000)
    p.add_argument("--device",            type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print("Loading model...")
    model, norm_stats, synergy_dim = load_model(args.checkpoint, device)

    print("Loading data...")
    emg, lang, gids, sess, meta = load_data(
        args.preprocessed_dir, norm_stats, args.max_samples)
    gesture_names = meta.get("gestures", list(GESTURES))
    n_gestures    = len(gesture_names)

    print(f"  {len(emg)} samples, {n_gestures} gestures")

    # ── 1. Correct labels (baseline) ─────────────────────────────────────────
    print("\nRunning: correct language labels...")
    z_correct = get_latents(model, emg, lang, device)

    # ── 2. Wrong labels (shuffled per gesture) ────────────────────────────────
    print("Running: wrong language labels (rotated by 1 gesture)...")
    # Build per-gesture mean embeddings
    gesture_mean_embs = np.zeros((n_gestures, lang.shape[1]), dtype=np.float32)
    for i in range(n_gestures):
        mask = gids == i
        if mask.sum() > 0:
            gesture_mean_embs[i] = lang[mask].mean(axis=0)

    # Rotate gesture labels by 1 (grasp→index_pick, index_pick→press, etc.)
    wrong_gids = (gids + 1) % n_gestures
    lang_wrong = gesture_mean_embs[wrong_gids]
    z_wrong    = get_latents(model, emg, lang_wrong, device)

    # ── 3. Null language (zeros) ──────────────────────────────────────────────
    print("Running: null language (zeros)...")
    lang_null = np.zeros_like(lang)
    z_null    = get_latents(model, emg, lang_null, device)

    # ── Compute shift statistics ──────────────────────────────────────────────
    shift_wrong = np.linalg.norm(z_wrong - z_correct, axis=1)
    shift_null  = np.linalg.norm(z_null  - z_correct, axis=1)

    print(f"\n{'='*55}")
    print(f"  Language dependence diagnostic")
    print(f"{'='*55}")
    print(f"  Shift (wrong label):  mean={shift_wrong.mean():.4f}  "
          f"median={np.median(shift_wrong):.4f}")
    print(f"  Shift (null label):   mean={shift_null.mean():.4f}  "
          f"median={np.median(shift_null):.4f}")
    print(f"  Original latent range: "
          f"dim1=[{z_correct[:,0].min():.2f}, {z_correct[:,0].max():.2f}]  "
          f"dim2=[{z_correct[:,1].min():.2f}, {z_correct[:,1].max():.2f}]")

    # Interpret
    latent_range = max(z_correct[:,0].max() - z_correct[:,0].min(),
                       z_correct[:,1].max() - z_correct[:,1].min())
    pct_wrong = shift_wrong.mean() / latent_range * 100
    pct_null  = shift_null.mean()  / latent_range * 100
    print(f"\n  Wrong label shift as % of latent range: {pct_wrong:.1f}%")
    print(f"  Null label shift as % of latent range:  {pct_null:.1f}%")
    if pct_wrong > 30:
        print("\n  ⚠ HIGH language dependence — network is using language as a shortcut.")
        print("    Consider training without language conditioning in f_emg (ablation).")
    elif pct_wrong > 10:
        print("\n  ⚡ MODERATE language dependence — language helps but EMG still drives.")
    else:
        print("\n  ✓ LOW language dependence — EMG signal is the primary driver.")
    print(f"{'='*55}\n")

    # ── 4. Trajectory test: one session over time ─────────────────────────────
    print("Running: trajectory test for one session...")
    npz    = np.load(args.preprocessed_dir / "preprocessed.npz")
    emg_all  = npz["emg_window"].astype(np.float32)
    lang_all = npz["language_embedding"].astype(np.float32)
    gid_all  = npz["gesture_id"].astype(np.int32)
    sess_all = npz["session"].astype(np.int32)
    emg_all  = normalize(emg_all, norm_stats, "emg_window")

    # Pick one session per gesture for trajectory
    traj_latents = {}
    for g in range(n_gestures):
        mask = gid_all == g
        unique_sess = np.unique(sess_all[mask])
        if len(unique_sess) == 0:
            continue
        s = unique_sess[0]
        smask = mask & (sess_all == s)
        idx   = np.where(smask)[0][:500]   # first 500 frames
        if len(idx) < 10:
            continue
        e = torch.from_numpy(emg_all[idx]).to(device)
        l = torch.from_numpy(lang_all[idx]).to(device)
        with torch.no_grad():
            z = model.emg_to_latent(e, l).cpu().numpy()
        traj_latents[g] = z

    # ── Plotting ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    scatter_by_gesture(axes[0], z_correct, gids, gesture_names,
                       "Correct language labels")
    scatter_by_gesture(axes[1], z_wrong,   gids, gesture_names,
                       "Wrong language labels (rotated +1)")
    scatter_by_gesture(axes[2], z_null,    gids, gesture_names,
                       "Null language (zeros)")

    plt.suptitle("Language Dependence Diagnostic — f_emg latent space", fontsize=13)
    plt.tight_layout()
    out = args.out_dir / "language_dependence.png"
    fig.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")

    # Trajectory plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Left: all gestures scatter
    scatter_by_gesture(axes[0], z_correct, gids, gesture_names,
                       "Full scatter (correct labels)", alpha=0.3)
    # Right: trajectory lines per gesture
    for g, z in traj_latents.items():
        name  = gesture_names[g] if g < len(gesture_names) else str(g)
        color = COLORS[g]
        axes[1].plot(z[:, 0], z[:, 1], color=color, alpha=0.6,
                     linewidth=1.0, label=name)
        axes[1].scatter(z[0, 0],  z[0, 1],  color=color, marker='o', s=60, zorder=5)
        axes[1].scatter(z[-1, 0], z[-1, 1], color=color, marker='X', s=80, zorder=5)
    axes[1].set_title("Latent trajectory per session (o=start, X=end)", fontsize=11)
    axes[1].set_xlabel("Latent dim 1")
    axes[1].set_ylabel("Latent dim 2")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.2)

    plt.suptitle("EMG Latent Trajectory — Does it trace a path or stay in one spot?",
                 fontsize=12)
    plt.tight_layout()
    out2 = args.out_dir / "latent_trajectory.png"
    fig.savefig(out2, dpi=150)
    plt.close()
    print(f"Saved: {out2}")

    # Shift distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(shift_wrong, bins=50, color="steelblue", alpha=0.8, edgecolor="white")
    axes[0].axvline(shift_wrong.mean(), color="red", linestyle="--",
                    label=f"Mean={shift_wrong.mean():.3f}")
    axes[0].set_title("Latent shift: correct → wrong label")
    axes[0].set_xlabel("L2 shift"); axes[0].legend()

    axes[1].hist(shift_null, bins=50, color="darkorange", alpha=0.8, edgecolor="white")
    axes[1].axvline(shift_null.mean(), color="red", linestyle="--",
                    label=f"Mean={shift_null.mean():.3f}")
    axes[1].set_title("Latent shift: correct → null label")
    axes[1].set_xlabel("L2 shift"); axes[1].legend()

    plt.suptitle("How much does language embedding affect f_emg output?", fontsize=12)
    plt.tight_layout()
    out3 = args.out_dir / "language_shift_distribution.png"
    fig.savefig(out3, dpi=150)
    plt.close()
    print(f"Saved: {out3}")

    print(f"\nAll diagnostics saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
