import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        # matches reference PositionalEmbedding: log(10000)/half_dim spacing
        emb = math.log(10000) / half
        emb = torch.exp(torch.arange(half, device=t.device) * -emb)
        emb = torch.outer(t.float(), emb)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class MLPDenoiser(nn.Module):
    """
    MLP denoiser matching A-MDM architecture exactly.

    Architecture (reference NoiseDecoder):
      fin(in_dim → hidden)                  -- initial projection, no norm/act
      [GroupNorm → SiLU → Linear(hidden+in_dim → hidden)] × n_layers
      Linear(hidden+in_dim → feature_dim)   -- output with skip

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

        # 4-layer time MLP matching reference: sin_emb → linear → silu → linear
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        in_dim = feature_dim * 2 + time_emb_dim

        # Initial projection: in_dim -> hidden (no norm/act, matching reference fin)
        self.fin = nn.Linear(in_dim, hidden)

        # n_layers blocks of: GroupNorm → SiLU → Linear(hidden+in_dim → hidden)
        self.norms = nn.ModuleList([nn.GroupNorm(16, hidden) for _ in range(n_layers)])
        self.blocks = nn.ModuleList([nn.Linear(hidden + in_dim, hidden) for _ in range(n_layers)])

        self.act = nn.SiLU()

        # Output with skip connection: Linear(hidden+in_dim → feature_dim)
        self.fco = nn.Linear(hidden + in_dim, feature_dim)

    def forward(
        self,
        x_prev: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_emb(t)
        inp = torch.cat([x_prev, x_t, t_emb], dim=-1)  # (B, in_dim)

        h = self.fin(inp)  # (B, hidden) — no norm/act

        for norm, block in zip(self.norms, self.blocks):
            # pre-norm: norm → act → linear+skip
            h = self.act(norm(h))
            h = block(torch.cat([h, inp], dim=-1))

        return self.fco(torch.cat([h, inp], dim=-1))
