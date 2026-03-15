import torch
import torch.nn as nn
import torch.nn.functional as F


class DDPM:
    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        self.T = timesteps
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alpha_bar = torch.cumprod(1.0 - betas, dim=0)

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
        n_steps: int | None = None,
    ) -> torch.Tensor:
        """Generate one frame given the previous clean frame.

        n_steps: number of denoising steps (default: full T).
            Use fewer steps (e.g. 40) for faster inference, as in A-MDM.
        """
        if n_steps is None or n_steps >= self.T:
            seq = list(range(self.T))
        else:
            seq = [
                round(i) for i in
                torch.linspace(0, self.T - 1, n_steps).tolist()
            ]

        x = torch.randn_like(x_prev)
        for i in reversed(range(len(seq))):
            t = seq[i]
            t_prev = seq[i - 1] if i > 0 else -1
            t_batch = torch.full(
                (x.shape[0],), t, device=x.device, dtype=torch.long
            )
            pred_noise = model(x_prev, x, t_batch)

            # Predict x0 from x_t and noise
            sqrt_ab_t = self.sqrt_alpha_bar[t]
            sqrt_one_minus_ab_t = self.sqrt_one_minus_alpha_bar[t]
            x0_pred = (x - sqrt_one_minus_ab_t * pred_noise) / sqrt_ab_t
            x0_pred = x0_pred.clamp(-5, 5)  # prevent explosion at high t

            if t_prev < 0:
                x = x0_pred
            else:
                # Re-noise to t_prev (DDIM deterministic update)
                sqrt_ab_prev = self.sqrt_alpha_bar[t_prev]
                sqrt_one_minus_ab_prev = self.sqrt_one_minus_alpha_bar[t_prev]
                x = sqrt_ab_prev * x0_pred + sqrt_one_minus_ab_prev * pred_noise

        return x

    def training_loss(
        self,
        model: nn.Module,
        x_prev: torch.Tensor,
        x0: torch.Tensor,
    ) -> torch.Tensor:
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        pred_noise = model(x_prev, x_t, t)
        return F.mse_loss(pred_noise, noise)
