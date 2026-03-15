from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset.motion_dataset import MotionDataset
from diffusion import DDPM
from model.denoiser import MLPDenoiser


@dataclass
class TrainConfig:
    cache_dir: str = "./data/cache"
    checkpoint_dir: str = "./checkpoints"
    batch_size: int = 256
    lr: float = 1e-4
    epochs: int = 500
    hidden: int = 1024
    n_layers: int = 10
    time_emb_dim: int = 128
    diffusion_steps: int = 1000
    save_every: int = 50
    device: str = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )


def train(cfg: TrainConfig) -> None:
    dataset = MotionDataset(cfg.cache_dir)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
    )

    model = MLPDenoiser(
        feature_dim=dataset.feature_dim,
        time_emb_dim=cfg.time_emb_dim,
        hidden=cfg.hidden,
        n_layers=cfg.n_layers,
    ).to(cfg.device)

    ddpm = DDPM(cfg.diffusion_steps).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Dataset: {len(dataset)} pairs | "
        f"feature_dim={dataset.feature_dim} | "
        f"params={n_params:,} | device={cfg.device}"
    )

    for epoch in range(cfg.epochs):
        total_loss = 0.0
        for x_prev, x_curr in loader:
            x_prev = x_prev.to(cfg.device)
            x_curr = x_curr.to(cfg.device)
            loss = ddpm.training_loss(model, x_prev, x_curr)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"epoch {epoch + 1:4d}/{cfg.epochs}  loss={avg_loss:.4f}")

        if (epoch + 1) % cfg.save_every == 0:
            ckpt_path = (
                f"{cfg.checkpoint_dir}/ckpt_{epoch + 1:04d}.pt"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg,
                },
                ckpt_path,
            )
            print(f"  saved {ckpt_path}")


if __name__ == "__main__":
    train(TrainConfig())
