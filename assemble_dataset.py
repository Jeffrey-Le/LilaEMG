"""
assemble_dataset.py
───────────────────
Assembles per-session preprocessed files into a single preprocessed.npz
that train_teleop.py can load directly.

Reads from preprocessed_sessions/<stem>/:
  - emg_window.npy    (N, 40, 8)
  - hand_state.npy    (N, K)
  - hand_velocity.npy (N, K)
  - language.npy      (768,)  — same vector for all N rows in this session

Writes preprocessed/preprocessed.npz with keys:
  emg_window          (Total, 320)  — flattened
  hand_state          (Total, K)
  hand_velocity       (Total, K)
  language_embedding  (Total, 768)
  gesture_id          (Total,)  int32
  session             (Total,)  int32

Also writes preprocessed/preprocessed_meta.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent

GESTURES = ("grasp", "index_pick", "press", "single_finger", "spray")
GESTURE_TO_ID = {g: i for i, g in enumerate(GESTURES)}


def parse_stem(stem: str) -> tuple[str, int]:
    m = re.match(r"^(.+)_(\d+)$", stem)
    if not m:
        raise ValueError(f"Cannot parse gesture/session from {stem!r}")
    return m.group(1).lower(), int(m.group(2))


def main() -> None:
    p = argparse.ArgumentParser(description="Assemble per-session npy files into preprocessed.npz")
    p.add_argument("--preprocessed-dir", type=Path,
                   default=PROJECT_ROOT / "preprocessed_sessions")
    p.add_argument("--out-dir", type=Path,
                   default=PROJECT_ROOT / "preprocessed")
    args = p.parse_args()

    pre_dir = args.preprocessed_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    session_dirs = sorted(
        d for d in pre_dir.iterdir()
        if d.is_dir() and (d / "emg_window.npy").is_file()
    )
    if not session_dirs:
        raise SystemExit(f"No session folders with emg_window.npy under {pre_dir}")

    emg_list, state_list, vel_list, lang_list = [], [], [], []
    gid_list, sess_list = [], []

    for sd in session_dirs:
        gesture, session_num = parse_stem(sd.name)
        if gesture not in GESTURE_TO_ID:
            print(f"  Skipping {sd.name}: unknown gesture '{gesture}'")
            continue

        emg  = np.load(sd / "emg_window.npy").astype(np.float32)    # (N, 40, 8)
        s    = np.load(sd / "hand_state.npy").astype(np.float32)     # (N, K)
        v    = np.load(sd / "hand_velocity.npy").astype(np.float32)  # (N, K)
        lang = np.load(sd / "language.npy").astype(np.float32)       # (768,)

        N = emg.shape[0]
        if N == 0:
            continue

        emg_flat = emg.reshape(N, -1)    # (N, 320)
        lang_rep  = np.tile(lang, (N, 1)) # (N, 768)

        emg_list.append(emg_flat)
        state_list.append(s)
        vel_list.append(v)
        lang_list.append(lang_rep)
        gid_list.append(np.full(N, GESTURE_TO_ID[gesture], dtype=np.int32))
        sess_list.append(np.full(N, session_num, dtype=np.int32))

        print(f"  {sd.name}: {N} samples, gesture={gesture} (id={GESTURE_TO_ID[gesture]})")

    emg_all  = np.concatenate(emg_list,   axis=0)
    s_all    = np.concatenate(state_list,  axis=0)
    v_all    = np.concatenate(vel_list,    axis=0)
    lang_all = np.concatenate(lang_list,   axis=0)
    gid_all  = np.concatenate(gid_list,    axis=0)
    sess_all = np.concatenate(sess_list,   axis=0)

    npz_path = out_dir / "preprocessed.npz"
    np.savez_compressed(
        npz_path,
        emg_window=emg_all,
        hand_state=s_all,
        hand_velocity=v_all,
        language_embedding=lang_all,
        gesture_id=gid_all,
        session=sess_all,
    )

    K = s_all.shape[1]
    meta = {
        "n_samples": int(emg_all.shape[0]),
        "n_synergy_components": K,
        "emg_window_length": int(emg_all.shape[1]),
        "language_embedding_dim": int(lang_all.shape[1]),
        "gestures": list(GESTURES),
        "note": "gesture_id[i] indexes gestures list. Assembled by assemble_dataset.py.",
    }
    meta_path = out_dir / "preprocessed_meta.json"
    with meta_path.open("w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nWrote {npz_path}  shape summary:")
    print(f"  emg_window:         {emg_all.shape}")
    print(f"  hand_state:         {s_all.shape}")
    print(f"  hand_velocity:      {v_all.shape}")
    print(f"  language_embedding: {lang_all.shape}")
    print(f"  gesture_id:         {gid_all.shape}")
    print(f"  session:            {sess_all.shape}")
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
