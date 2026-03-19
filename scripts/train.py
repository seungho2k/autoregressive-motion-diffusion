import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List

import torch
import torch._inductor.config as inductor_config
from torch.utils.data import DataLoader

from dataset.motion_dataset import MotionDataset
from model.config import TrainConfig
from model.diffusion import DDPM
from model.denoiser import MLPDenoiser


class _Tee:
    def __init__(self, *files):
        self._files = files

    def write(self, data):
        for f in self._files:
            f.write(data)
            f.flush()

    def flush(self):
        for f in self._files:
            f.flush()


def _build_schedule(cfg: TrainConfig) -> List[float]:
    """
    Build per-epoch student probability schedule.
    0.0 = pure teacher, 1.0 = pure student.
    """
    schedule = [0.0] * cfg.initial_teacher_epochs
    cycle = [0.0] * cfg.teacher_epochs + [1.0] * cfg.student_epochs
    schedule += cycle * cfg.anneal_times
    schedule += [0.0] * cfg.end_teacher_epochs
    return schedule


def train(cfg: TrainConfig, run_dir: Path) -> None:
    torch.set_float32_matmul_precision("high")
    inductor_config.max_autotune_gemm = True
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
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
    ).to(cfg.device)

    ddpm = DDPM(cfg.diffusion_steps).to(cfg.device)
    raw_model = model
    ema_model = MLPDenoiser(
        feature_dim=dataset.feature_dim,
        time_emb_dim=cfg.time_emb_dim,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
    ).to(cfg.device)
    ema_model.load_state_dict(raw_model.state_dict())
    ema_model.requires_grad_(False)

    if cfg.device == "cuda":
        model = torch.compile(model)

    # AdamW like reference (trainer_base uses AdamW)
    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=cfg.lr)

    schedule = _build_schedule(cfg)
    total_epochs = len(schedule)

    # LR: linear decay from lr to lr_min over total_epochs (matching reference)
    def lr_lambda(epoch: int) -> float:
        return 1.0 - (1.0 - cfg.lr_min / cfg.lr) * epoch / max(total_epochs, 1)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    ema_step = 0

    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=cfg.device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        ema_step = ckpt.get("ema_step", 0)
        for _ in range(start_epoch):
            scheduler.step()
        print(f"Resumed from {cfg.resume} (epoch {start_epoch})")

    n_params = sum(p.numel() for p in raw_model.parameters())
    print(
        f"Run: {run_dir}\n"
        f"Dataset: {len(dataset)} seqs | "
        f"feature_dim={dataset.feature_dim} | "
        f"params={n_params:,} | device={cfg.device} | "
        f"total_epochs={total_epochs}"
    )

    train_start = time.time()
    for epoch in range(start_epoch, total_epochs):
        epoch_start = time.time()
        total_loss = 0.0
        p_student = schedule[epoch]

        for seqs in loader:
            seqs = seqs.to(cfg.device)  # (B, nr+1, D)

            if p_student == 0.0:
                # Pure teacher forcing: train on one consecutive pair
                # (matches reference compute_teacher_loss)
                x_prev = seqs[:, 0]
                x_target = seqs[:, 1]
                loss = ddpm.training_loss(model, x_prev, x_target)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            else:
                # Student forcing: rollout with autoregressive conditioning.
                # For each rollout step, compute both teacher and student losses
                # (matches reference compute_student_loss with full_T=False).
                batch_loss_sum = 0.0
                x_cond = seqs[:, 0]  # start from GT

                for step in range(cfg.nr - 1):
                    x_target = seqs[:, step + 1]

                    # Teacher loss: always use GT conditioning
                    loss_teacher = ddpm.training_loss(model, seqs[:, step], x_target)

                    # Student loss: use autoregressive conditioning
                    loss_student = ddpm.training_loss(model, x_cond, x_target)

                    loss = loss_teacher + loss_student

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                    optimizer.step()
                    batch_loss_sum += loss.item()

                    # Generate next conditioning frame (no grad)
                    with torch.no_grad():
                        x_cond = ddpm.sample_frame(model, x_cond)

                total_loss += batch_loss_sum / max(cfg.nr - 1, 1)

            # EMA update (delayed start like reference ema_start=1000)
            ema_step += 1
            if ema_step >= cfg.ema_start:
                with torch.no_grad():
                    for ema_p, p in zip(ema_model.parameters(), raw_model.parameters()):
                        ema_p.lerp_(p, 1.0 - cfg.ema_decay)

        scheduler.step()

        avg_loss = total_loss / len(loader)
        epoch_time = time.time() - epoch_start
        elapsed = time.time() - train_start
        remaining = elapsed / (epoch - start_epoch + 1) * (total_epochs - epoch - 1)
        lr = scheduler.get_last_lr()[0]
        print(
            f"epoch {epoch + 1:4d}/{total_epochs}  loss={avg_loss:.4f}"
            f"  p_student={p_student:.1f}  lr={lr:.2e}"
            f"  epoch={epoch_time:.1f}s  elapsed={elapsed/60:.1f}m"
            f"  ETA={remaining/60:.1f}m"
        )

        if (epoch + 1) % cfg.save_every == 0:
            ckpt_path = checkpoint_dir / f"ckpt_{epoch + 1:04d}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "ema_step": ema_step,
                    "model": raw_model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg,
                },
                ckpt_path,
            )
            print(f"  saved {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", help="config JSON file (configs/*.json)")
    parser.add_argument("--resume", help="checkpoint path to resume from")
    args = parser.parse_args()

    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg: TrainConfig = ckpt["config"]
        cfg.resume = args.resume
        # run dir is parent of checkpoints/
        run_dir = Path(args.resume).parent.parent
    elif args.config:
        cfg = TrainConfig.from_json(args.config)
        run_name = Path(args.config).stem
        dt = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path("runs") / f"{run_name}_{dt}"
    else:
        cfg = TrainConfig()
        dt = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path("runs") / f"run_{dt}"

    run_dir.mkdir(parents=True, exist_ok=True)

    log_file = open(run_dir / "train.log", "a")
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)

    cfg.to_json(run_dir / "config.json")
    train(cfg, run_dir)
