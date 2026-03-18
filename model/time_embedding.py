import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        emb = math.log(10000) / half
        emb = torch.exp(torch.arange(half, device=t.device) * -emb)
        emb = torch.outer(t.float(), emb)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)
