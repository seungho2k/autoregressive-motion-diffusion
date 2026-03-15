from dataclasses import dataclass
from pathlib import Path
import time

import torch
import torch._inductor.config as inductor_config
from torch.utils.data import DataLoader

from dataset.motion_dataset import MotionDataset
from diffusion import DDPM
from model.denoiser import MLPDenoiser


@dataclass
class TrainConfig:
    cache_dir: str = "./data/cache"
    checkpoint_dir: str = "./checkpoints"
    batch_size: int = 32768
    lr: float = 1e-4
    epochs: int = 500
    hidden: int = 1024
    n_layers: int = 10
    time_emb_dim: int = 128
    diffusion_steps: int = 1000
    save_every: int = 50
    num_workers: int = 4
    device: str = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )


def train(cfg: TrainConfig) -> None:
    torch.set_float32_matmul_precision("high")
    inductor_config.max_autotune_gemm = False
    dataset = MotionDataset(cfg.cache_dir)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.device == "cuda",
        persistent_workers=cfg.num_workers > 0,
        drop_last=True,
        multiprocessing_context="spawn" if cfg.num_workers > 0 else None,
    )

    model = MLPDenoiser(
        feature_dim=dataset.feature_dim,
        time_emb_dim=cfg.time_emb_dim,
        hidden=cfg.hidden,
        n_layers=cfg.n_layers,
    ).to(cfg.device)

    ddpm = DDPM(cfg.diffusion_steps).to(cfg.device)
    raw_model = model
    if cfg.device == "cuda":
        model = torch.compile(model, mode="reduce-overhead")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=1e-6
    )

    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Dataset: {len(dataset)} pairs | "
        f"feature_dim={dataset.feature_dim} | "
        f"params={n_params:,} | device={cfg.device}"
    )

    train_start = time.time()
    for epoch in range(cfg.epochs):
        epoch_start = time.time()
        total_loss = 0.0
        for x_prev, x_curr in loader:
            x_prev = x_prev.to(cfg.device)
            x_curr = x_curr.to(cfg.device)
            loss = ddpm.training_loss(model, x_prev, x_curr)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        avg_loss = total_loss / len(loader)
        epoch_time = time.time() - epoch_start
        elapsed = time.time() - train_start
        remaining = epoch_time * (cfg.epochs - epoch - 1)
        lr = scheduler.get_last_lr()[0]
        print(
            f"epoch {epoch + 1:4d}/{cfg.epochs}  loss={avg_loss:.4f}"
            f"  lr={lr:.2e}"
            f"  epoch={epoch_time:.1f}s  elapsed={elapsed/60:.1f}m  ETA={remaining/60:.1f}m"
        )

        if (epoch + 1) % cfg.save_every == 0:
            ckpt_path = (
                f"{cfg.checkpoint_dir}/ckpt_{epoch + 1:04d}.pt"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg,
                },
                ckpt_path,
            )
            print(f"  saved {ckpt_path}")


if __name__ == "__main__":
    train(TrainConfig())
