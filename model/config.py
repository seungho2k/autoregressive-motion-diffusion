from dataclasses import dataclass

import torch


@dataclass
class TrainConfig:
    cache_dir: str = "./data/cache"
    checkpoint_dir: str = "./checkpoints"
    resume: str = ""        # path to checkpoint to resume from
    batch_size: int = 4096
    lr: float = 1e-3        # reference uses 0.001
    lr_min: float = 1e-6
    hidden: int = 1024
    n_layers: int = 8
    time_emb_dim: int = 64
    ema_decay: float = 0.99
    ema_start: int = 1000   # EMA only after this many batch steps
    diffusion_steps: int = 8
    nr: int = 3             # rollout length (dataset seq_len)
    # Training schedule (matching reference LAFAN1 config scaled to fewer epochs):
    # initial_teacher_epochs pure teacher-only, then cycles of (teacher_epochs + student_epochs)
    initial_teacher_epochs: int = 400
    teacher_epochs: int = 3
    student_epochs: int = 2
    anneal_times: int = 100  # number of teacher/student cycles after warmup
    save_every: int = 50
    num_workers: int = 8
    device: str = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
