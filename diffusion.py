import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DDPM:
    def __init__(
        self,
        timesteps: int = 1000,
        s: float = 0.008,
    ):
        self.T = timesteps
        # Cosine schedule (Nichol & Dhariwal 2021)
        steps = torch.arange(timesteps + 1)
        f = torch.cos((steps / timesteps + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bar = f / f[0]
        betas = (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(max=0.999)
        alpha_bar = alpha_bar[1:]

        self.betas = betas
        self.sqrt_alpha_bar = alpha_bar.sqrt()
        self.sqrt_one_minus_alpha_bar = (1 - alpha_bar).sqrt()

    def to(self, device: str) -> "DDPM":
        self.betas = self.betas.to(device)
        self.sqrt_alpha_bar = self.sqrt_alpha_bar.to(device)
        self.sqrt_one_minus_alpha_bar = (
            self.sqrt_one_minus_alpha_bar.to(device)
        )
        return self

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        s1 = self.sqrt_alpha_bar[t][:, None]
        s2 = self.sqrt_one_minus_alpha_bar[t][:, None]
        return s1 * x0 + s2 * noise

    def p_sample(
        self,
        model: nn.Module,
        x_prev: torch.Tensor,
        x_t: torch.Tensor,
        t: int,
    ) -> torch.Tensor:
        """One reverse diffusion step: x_t -> x_{t-1}."""
        t_batch = torch.full(
            (x_t.shape[0],), t, device=x_t.device, dtype=torch.long
        )
        pred_noise = model(x_prev, x_t, t_batch)

        beta_t = self.betas[t]
        sqrt_alpha_t = (1.0 - beta_t).sqrt()
        sqrt_one_minus_ab = self.sqrt_one_minus_alpha_bar[t]

        mean = (x_t - beta_t / sqrt_one_minus_ab * pred_noise) / sqrt_alpha_t
        if t == 0:
            return mean
        return mean + beta_t.sqrt() * torch.randn_like(x_t)

    @torch.no_grad()
    def sample_frame(
        self,
        model: nn.Module,
        x_prev: torch.Tensor,
    ) -> torch.Tensor:
        """Generate one frame given the previous clean frame."""
        x = torch.randn_like(x_prev)
        for t in reversed(range(self.T)):
            x = self.p_sample(model, x_prev, x, t)
        return x

    def training_loss(
        self,
        model: nn.Module,
        x_prev: torch.Tensor,
        x0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (loss, x0_pred). x0_pred is detached for student forcing."""
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        pred_noise = model(x_prev, x_t, t)
        loss = F.l1_loss(pred_noise, noise)

        x0_pred = (
            (x_t - self.sqrt_one_minus_alpha_bar[t][:, None] * pred_noise)
            / self.sqrt_alpha_bar[t][:, None].clamp(min=1e-3)
        ).detach().clamp(-5, 5)

        return loss, x0_pred
