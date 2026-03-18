import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cosine_betas(T: int, s: float = 0.008) -> torch.Tensor:
    """Cosine noise schedule(Nichol & Dhariwal 2021)"""
    t = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((t / T) + s) / (1.0 + s) * math.pi / 2.0) ** 2
    alpha_bar = f / f[0]
    betas = 1.0 - alpha_bar[1:] / alpha_bar[:-1]
    return betas.clamp(max=0.999).float()


class DDPM:
    def __init__(self, timesteps: int = 8):
        self.T = timesteps
        betas = _cosine_betas(timesteps)

        alphas = 1.0 - betas
        alpha_bar = alphas.cumprod(dim=0)

        self.betas = betas
        self.alphas = alphas
        self.sqrt_alpha_bar = alpha_bar.sqrt()
        self.sqrt_one_minus_alpha_bar = (1.0 - alpha_bar).sqrt()

        # for reverse step: (x_t - remove_noise_coeff * eps) * recip_sqrt_alpha
        self.remove_noise_coeff = betas / (1.0 - alpha_bar).sqrt()
        self.recip_sqrt_alpha = (1.0 / alphas).sqrt()
        self.sigma = betas.sqrt()

    def to(self, device: str) -> "DDPM":
        for attr in (
            "betas",
            "alphas",
            "sqrt_alpha_bar",
            "sqrt_one_minus_alpha_bar",
            "remove_noise_coeff",
            "recip_sqrt_alpha",
            "sigma",
        ):
            setattr(self, attr, getattr(self, attr).to(device))
        return self

    def q_sample(
        self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """Forward process: x0 -> x_t."""
        s1 = self.sqrt_alpha_bar[t][:, None]
        s2 = self.sqrt_one_minus_alpha_bar[t][:, None]
        return s1 * x0 + s2 * noise

    def p_sample(
        self, model: nn.Module, x_prev: torch.Tensor, x_t: torch.Tensor, t: int
    ) -> torch.Tensor:
        """Reverse diffusion step: x_t -> x_{t-1}."""
        t_batch = torch.full((x_t.shape[0],), t, device=x_t.device, dtype=torch.long)
        pred_noise = model(x_prev, x_t, t_batch)

        mean = x_t - self.remove_noise_coeff[t] * pred_noise
        mean = mean * self.recip_sqrt_alpha[t]

        if t == 0:
            return mean
        return mean + self.sigma[t] * torch.randn_like(x_t)

    @torch.no_grad()
    def sample_frame(self, model: nn.Module, x_prev: torch.Tensor) -> torch.Tensor:
        """Generate one frame given the previous clean frame."""
        x = torch.randn_like(x_prev)
        for t in reversed(range(self.T)):
            x = self.p_sample(model, x_prev, x, t)
        return x

    def training_loss(
        self, model: nn.Module, x_prev: torch.Tensor, x0: torch.Tensor
    ) -> torch.Tensor:
        """Pick a random t, predict the noise, compute L1 loss against the true noise."""
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        pred_noise = model(x_prev, x_t, t)
        return F.l1_loss(pred_noise, noise)
