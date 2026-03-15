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
    10-layer FC denoiser.

    Input:  concat(x_prev, x_t_f, time_emb)
    Output: predicted noise for frame f
    """

    def __init__(
        self,
        feature_dim: int,
        time_emb_dim: int = 128,
        hidden: int = 1024,
        n_layers: int = 10,
    ):
        super().__init__()

        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
        )

        in_dim = feature_dim * 2 + time_emb_dim
        layers: list[nn.Module] = [
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
        ]
        for _ in range(n_layers - 1):
            layers += [
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.LayerNorm(hidden),
            ]
        self.net = nn.Sequential(*layers)
        self.out = nn.Linear(hidden, feature_dim)

    def forward(
        self,
        x_prev: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        # x_prev, x_t: (B, feature_dim), t: (B,)
        t_emb = self.time_emb(t)
        h = torch.cat([x_prev, x_t, t_emb], dim=-1)
        return self.out(self.net(h))
