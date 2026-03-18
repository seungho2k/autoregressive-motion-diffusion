import torch
import torch.nn as nn

from .time_embedding import SinusoidalTimeEmbedding


class MLPDenoiser(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        time_emb_dim: int = 64,
        hidden_dim: int = 1024,
        n_layers: int = 8,
    ):
        super().__init__()

        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # Initial projection
        in_dim = feature_dim * 2 + time_emb_dim
        self.initial = nn.Linear(in_dim, hidden_dim)

        # Hidden layers: [LayerNorm, SiLU, and Linear] x n_layers
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(n_layers)])
        self.activation = nn.SiLU()
        self.blocks = nn.ModuleList(
            [nn.Linear(hidden_dim + in_dim, hidden_dim) for _ in range(n_layers)]
        )

        # Final output layer
        self.final = nn.Linear(hidden_dim + in_dim, feature_dim)

    def forward(
        self,
        x_prev: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_emb(t)
        inp = torch.cat([x_prev, x_t, t_emb], dim=-1)

        h = self.initial(inp)

        for norm, block in zip(self.norms, self.blocks):
            h = norm(h)
            h = self.activation(h)
            h = block(torch.cat([h, inp], dim=-1))

        return self.final(torch.cat([h, inp], dim=-1))
