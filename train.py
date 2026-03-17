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
    resume: str = ""        # path to checkpoint to resume from
    batch_size: int = 4096
    lr: float = 1e-4
    epochs: int = 500
    hidden: int = 1024
    n_layers: int = 10
    time_emb_dim: int = 64
    ema_decay: float = 0.99
    diffusion_steps: int = 40
    nr: int = 4          # student forcing rollout length
    teacher_epochs: int = 4  # epochs of teacher forcing per cycle
    student_epochs: int = 1  # epochs of student forcing per cycle
    save_every: int = 50
    num_workers: int = 8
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
    dataset = MotionDataset(cfg.cache_dir, seq_len=cfg.nr)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.device == "cuda",
        persistent_workers=cfg.num_workers > 0,
        prefetch_factor=2 if cfg.num_workers > 0 else None,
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
    ema_model = MLPDenoiser(
        feature_dim=dataset.feature_dim,
        time_emb_dim=cfg.time_emb_dim,
        hidden=cfg.hidden,
        n_layers=cfg.n_layers,
    ).to(cfg.device)
    ema_model.load_state_dict(raw_model.state_dict())
    ema_model.requires_grad_(False)

    if cfg.device == "cuda":
        model = torch.compile(model)
    optimizer = torch.optim.Adam(raw_model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=1e-6
    )

    start_epoch = 0
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=cfg.device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        for _ in range(start_epoch):
            scheduler.step()
        print(f"Resumed from {cfg.resume} (epoch {start_epoch})")

    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    n_params = sum(p.numel() for p in raw_model.parameters())
    print(
        f"Dataset: {len(dataset)} seqs | "
        f"feature_dim={dataset.feature_dim} | "
        f"params={n_params:,} | device={cfg.device}"
    )

    train_start = time.time()
    for epoch in range(start_epoch, cfg.epochs):
        epoch_start = time.time()
        total_loss = 0.0

        # 4:1 cycle — pure teacher for teacher_epochs, pure student for student_epochs
        cycle = cfg.teacher_epochs + cfg.student_epochs
        p_student = 1.0 if (epoch % cycle) >= cfg.teacher_epochs else 0.0

        for seqs in loader:
            seqs = seqs.to(cfg.device)  # (B, nr+1, D)
            x_cond = seqs[:, 0]         # start with ground truth x_prev

            batch_loss = torch.zeros(1, device=cfg.device)
            for step in range(cfg.nr):
                x_target = seqs[:, step + 1]
                loss = ddpm.training_loss(model, x_cond, x_target)
                batch_loss = batch_loss + loss

                # Scheduled sampling: student or teacher for next conditioning
                if torch.rand(1).item() < p_student:
                    # Full denoising for stable student conditioning
                    x_cond = ddpm.sample_frame(model, x_cond)
                else:
                    x_cond = x_target  # teacher: use ground truth

            optimizer.zero_grad()
            (batch_loss / cfg.nr).backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            optimizer.step()
            total_loss += (batch_loss / cfg.nr).item()

            # EMA update
            with torch.no_grad():
                for ema_p, p in zip(
                    ema_model.parameters(), raw_model.parameters()
                ):
                    ema_p.lerp_(p, 1.0 - cfg.ema_decay)

        scheduler.step()

        avg_loss = total_loss / len(loader)
        epoch_time = time.time() - epoch_start
        elapsed = time.time() - train_start
        remaining = elapsed / (epoch + 1) * (cfg.epochs - epoch - 1)
        lr = scheduler.get_last_lr()[0]
        print(
            f"epoch {epoch + 1:4d}/{cfg.epochs}  loss={avg_loss:.4f}"
            f"  p_student={p_student:.2f}  lr={lr:.2e}"
            f"  epoch={epoch_time:.1f}s  elapsed={elapsed/60:.1f}m"
            f"  ETA={remaining/60:.1f}m"
        )

        if (epoch + 1) % cfg.save_every == 0:
            ckpt_path = (
                f"{cfg.checkpoint_dir}/ckpt_{epoch + 1:04d}.pt"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model": raw_model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg,
                },
                ckpt_path,
            )
            print(f"  saved {ckpt_path}")


if __name__ == "__main__":
    import sys
    resume = sys.argv[1] if len(sys.argv) > 1 else ""
    train(TrainConfig(resume=resume))
