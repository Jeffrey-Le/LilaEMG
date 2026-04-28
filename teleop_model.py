"""
LILA-style latent action model for EMG teleoperation.

Training stages are implemented in train_teleop.py; this module defines nn.Modules only

New Addition additions over base teleop_model.py:
  - EMGNetwork: flat MLP -> temporal CNN + language conditioning
  - GestureCenterLoss: center pull/push loss for organized latent space
  - blend_synergy_states: updated docstring for per-dim alpha
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── FiLM ─────────────────────────────────────────────────────────────────────

class FiLM(nn.Module):
    """Map language embedding to per-feature scale and shift (gamma, beta)."""

    def __init__(self, language_dim: int, feature_dim: int, hidden_dim: int | None = None):
        super().__init__()
        h = hidden_dim if hidden_dim is not None else feature_dim
        self.net = nn.Sequential(
            nn.Linear(language_dim, h),
            nn.ReLU(inplace=True),
            nn.Linear(h, 2 * feature_dim),
        )
        self.feature_dim = feature_dim

    def forward(self, language_embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gb = self.net(language_embedding)
        gamma, beta = gb.split(self.feature_dim, dim=-1)
        return gamma, beta


# ─── ActionEncoder ────────────────────────────────────────────────────────────

class ActionEncoder(nn.Module):
    """
    E_a: compress current synergy state + ground-truth synergy velocity to a 2D latent.
    Used only in training. Does not see language.
    """

    def __init__(self, synergy_dim: int, latent_dim: int = 2,
                 hidden_dim: int = 256, num_hidden: int = 2):
        super().__init__()
        self.synergy_dim = synergy_dim
        self.latent_dim  = latent_dim
        layers: list[nn.Module] = []
        d = 2 * synergy_dim
        for _ in range(num_hidden):
            layers += [nn.Linear(d, hidden_dim), nn.ReLU(inplace=True)]
            d = hidden_dim
        layers.append(nn.Linear(d, latent_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, hand_state: torch.Tensor, hand_velocity: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([hand_state, hand_velocity], dim=-1))


# ─── EMGNetwork ───────────────────────────────────────────────────────────────

class EMGNetwork(nn.Module):
    """
    f_emg: [EMG window (8, 40) + language_embedding (768)] -> 2D latent.

    Three improvements over flat MLP baseline:
    1. Temporal CNN over EMG time axis — captures muscle activation onset patterns
    2. Language conditioning — disambiguates latent region for similar gestures
    3. Dropout for regularization

    Accepts emg_window as (batch, 320) flat or (batch, 8, 40) — reshapes internally.
    """

    def __init__(self, emg_channels: int = 8, emg_timesteps: int = 40,
                 latent_dim: int = 2, hidden_dim: int = 256, language_dim: int = 768,
                 use_language: bool = True):
        super().__init__()
        self.emg_channels  = emg_channels
        self.emg_timesteps = emg_timesteps
        self.use_language  = use_language

        # Temporal CNN: (B, 8, 40) -> (B, hidden_dim)
        self.conv = nn.Sequential(
            nn.Conv1d(emg_channels, 32,        kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Conv1d(32,          64,         kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Conv1d(64,          hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )

        # Language projection: 768 -> hidden_dim // 2 (None if disabled)
        if use_language:
            self.lang_proj = nn.Sequential(
                nn.Linear(language_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
            )
            fusion_dim = hidden_dim + hidden_dim // 2
        else:
            self.lang_proj = None
            fusion_dim = hidden_dim

        # Fusion head: CNN (+ language) -> latent
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, emg_window: torch.Tensor,
                language_embedding: torch.Tensor | None = None) -> torch.Tensor:
        if emg_window.dim() == 2:
            emg_window = emg_window.reshape(
                emg_window.shape[0], self.emg_channels, self.emg_timesteps)

        emg_feat = self.conv(emg_window).squeeze(-1)    # (B, hidden_dim)

        if self.use_language and self.lang_proj is not None:
            if language_embedding is None:
                language_embedding = torch.zeros(
                    emg_feat.shape[0], 768, device=emg_feat.device)
            lang_feat = self.lang_proj(language_embedding)  # (B, hidden_dim // 2)
            fused = torch.cat([emg_feat, lang_feat], dim=-1)
        else:
            fused = emg_feat                              # EMG only

        return self.head(fused)


# ─── ActionDecoder ────────────────────────────────────────────────────────────

class ActionDecoder(nn.Module):
    """
    D: (hand_state, latent, language_embedding) -> synergy velocity.
    FiLM conditioning applied at every hidden layer.
    """

    def __init__(self, synergy_dim: int, latent_dim: int = 2, language_dim: int = 768,
                 hidden_dim: int = 256, num_film_layers: int = 2, use_language: bool = True):
        super().__init__()
        self.use_language    = use_language
        self.num_film_layers = num_film_layers

        self.fc_in = nn.Linear(synergy_dim + latent_dim, hidden_dim)
        self.films = (nn.ModuleList(
            FiLM(language_dim, hidden_dim, hidden_dim=hidden_dim)
            for _ in range(num_film_layers)
        ) if use_language else None)
        self.fc_hidden = nn.ModuleList(
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_film_layers - 1))
        self.fc_out = nn.Linear(hidden_dim, synergy_dim)

    def forward(self, hand_state: torch.Tensor, latent: torch.Tensor,
                language_embedding: torch.Tensor | None = None) -> torch.Tensor:
        if self.use_language and language_embedding is None:
            raise ValueError("language_embedding required when use_language=True")

        h = self.fc_in(torch.cat([hand_state, latent], dim=-1))
        for i in range(self.num_film_layers):
            if self.use_language and self.films is not None:
                gamma, beta = self.films[i](language_embedding)
                h = gamma * h + beta
            h = F.relu(h, inplace=True)
            if i < self.num_film_layers - 1:
                h = self.fc_hidden[i](h)
        return self.fc_out(h)


# ─── GestureCenterLoss ────────────────────────────────────────────────────────

class GestureCenterLoss(nn.Module):
    """
    Organizes E_a's 2D latent space by gesture during Stage 1.

    Without this, the encoder uses arbitrary 2D coords per sample —
    Stage 2 has no consistent latent region to aim for per gesture.

    Pull: same-gesture latents toward their learnable center.
    Push: gesture centers apart from each other (margin = 1.0).
    """

    def __init__(self, n_gestures: int = 5, latent_dim: int = 2):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(n_gestures, latent_dim))

    def forward(self, latent: torch.Tensor, gesture_ids: torch.Tensor) -> torch.Tensor:
        pull  = F.mse_loss(latent, self.centers[gesture_ids].detach())
        dists = torch.cdist(self.centers, self.centers)
        mask  = ~torch.eye(self.centers.shape[0], dtype=torch.bool, device=self.centers.device)
        push  = torch.clamp(1.0 - dists[mask], min=0.0).mean()
        return pull + 0.5 * push


# ─── LilaTeleopModel ──────────────────────────────────────────────────────────

class LilaTeleopModel(nn.Module):
    """
    Full model graph: encoder + emg + decoder + center_loss.

    Typical forwards:
      Stage 1: z = encoder(s, v); v_hat = decoder(s, z, lang)
               + center_loss(z, gesture_ids) for latent organization
      Stage 2: z_star = encoder(s, v); z_emg = emg(emg_window, lang)
               loss = MSE(z_emg, z_star)
      Inference: z = emg(emg_window, lang); v_hat = decoder(s, z, lang)
    """

    def __init__(self, synergy_dim: int, latent_dim: int = 2, emg_dim: int = 320,
                 language_dim: int = 768, hidden_dim: int = 256,
                 encoder_hidden_layers: int = 2, emg_hidden_layers: int = 2,
                 decoder_film_layers: int = 2, decoder_use_language: bool = True,
                 emg_use_language: bool = True,
                 n_gestures: int = 5):
        super().__init__()
        self.synergy_dim  = synergy_dim
        self.latent_dim   = latent_dim
        self.language_dim = language_dim

        emg_channels  = 8
        emg_timesteps = emg_dim // emg_channels  # 320 // 8 = 40

        self.encoder = ActionEncoder(
            synergy_dim, latent_dim,
            hidden_dim=hidden_dim, num_hidden=encoder_hidden_layers)
        self.emg = EMGNetwork(
            emg_channels=emg_channels, emg_timesteps=emg_timesteps,
            latent_dim=latent_dim, hidden_dim=hidden_dim, language_dim=language_dim,
            use_language=emg_use_language)
        self.decoder = ActionDecoder(
            synergy_dim=synergy_dim, latent_dim=latent_dim,
            language_dim=language_dim, hidden_dim=hidden_dim,
            num_film_layers=decoder_film_layers, use_language=decoder_use_language)
        self.center_loss = GestureCenterLoss(
            n_gestures=n_gestures, latent_dim=latent_dim)

    def encode_action(self, hand_state: torch.Tensor,
                      hand_velocity: torch.Tensor) -> torch.Tensor:
        return self.encoder(hand_state, hand_velocity)

    def emg_to_latent(self, emg_window: torch.Tensor,
                      language_embedding: torch.Tensor | None = None) -> torch.Tensor:
        return self.emg(emg_window, language_embedding)

    def decode(self, hand_state: torch.Tensor, latent: torch.Tensor,
               language_embedding: torch.Tensor | None = None) -> torch.Tensor:
        return self.decoder(hand_state, latent, language_embedding)

    def gesture_center_loss(self, latent: torch.Tensor,
                            gesture_ids: torch.Tensor) -> torch.Tensor:
        return self.center_loss(latent, gesture_ids)

    def forward_emg_pipeline(self, hand_state: torch.Tensor, emg_window: torch.Tensor,
                             language_embedding: torch.Tensor | None = None) -> torch.Tensor:
        """End-to-end inference: EMG -> latent -> velocity."""
        z = self.emg_to_latent(emg_window, language_embedding)
        return self.decode(hand_state, z, language_embedding)


# ─── Vision-EMG blend ─────────────────────────────────────────────────────────

def blend_synergy_states(vision_state: torch.Tensor, emg_integrated_state: torch.Tensor,
                         alpha: torch.Tensor) -> torch.Tensor:
    """
    Fixed convex blend: alpha * vision + (1 - alpha) * emg.
    alpha = per-landmark visibility from MediaPipe, mapped to synergy joints.
    alpha=1: trust vision fully. alpha=0: trust EMG fully.

    Args:
        vision_state:         (batch, synergy_dim) or (synergy_dim,)
        emg_integrated_state: same shape
        alpha:                scalar, (batch, 1), or (batch, synergy_dim) in [0, 1]
    """
    if alpha.dim() == 1:
        alpha = alpha.unsqueeze(-1)
    return alpha * vision_state + (1.0 - alpha) * emg_integrated_state
