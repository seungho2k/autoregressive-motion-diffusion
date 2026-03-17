import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=t.device)
            / max(half - 1, 1)
        )
        emb = t[:, None].float() * freq[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class MLPDenoiser(nn.Module):
    """
    MLP denoiser with skip connections (A-MDM style).

    At every layer, concat(x_prev, x_t, t_emb) is re-injected so the
    model always has direct access to the conditioning and noisy input.

    Input:  x_prev (B, D), x_t (B, D), t (B,)
    Output: predicted noise (B, D)
    """

    def __init__(
        self,
        feature_dim: int,
        time_emb_dim: int = 64,
        hidden: int = 1024,
        n_layers: int = 8,
    ):
        super().__init__()

        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
        )

        in_dim = feature_dim * 2 + time_emb_dim

        # First layer: in_dim -> hidden
        # Subsequent layers: (hidden + in_dim) -> hidden  (skip connection)
        self.layers = nn.ModuleList(
            [nn.Linear(in_dim, hidden)]
            + [nn.Linear(hidden + in_dim, hidden) for _ in range(n_layers - 1)]
        )
        # GroupNorm(16, hidden) — matches A-MDM; hidden=1024 is divisible by 16
        self.norms = nn.ModuleList(
            [nn.GroupNorm(16, hidden) for _ in range(n_layers)]
        )
        self.act = nn.SiLU()
        self.out = nn.Linear(hidden, feature_dim)

    def forward(
        self,
        x_prev: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_emb(t)
        inp = torch.cat([x_prev, x_t, t_emb], dim=-1)  # (B, in_dim)

        # First layer
        h = self.layers[0](inp)
        h = self.act(self.norms[0](h.unsqueeze(-1)).squeeze(-1))

        # Subsequent layers with skip connections
        for layer, norm in zip(self.layers[1:], self.norms[1:]):
            h = layer(torch.cat([h, inp], dim=-1))
            h = self.act(norm(h.unsqueeze(-1)).squeeze(-1))

        return self.out(h)
