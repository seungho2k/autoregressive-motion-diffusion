import json
from dataclasses import asdict, dataclass

import torch


@dataclass
class TrainConfig:
    cache_dir: str = "./data/cache"
    resume: str = ""
    batch_size: int = 4096
    lr: float = 1e-3
    lr_min: float = 1e-6
    hidden_dim: int = 1024
    n_layers: int = 8
    time_emb_dim: int = 64
    ema_decay: float = 0.99
    ema_start: int = 1000
    diffusion_steps: int = 8
    nr: int = 3  # rollout length

    # Training schedule:
    initial_teacher_epochs: int = 2100
    teacher_epochs: int = 4
    student_epochs: int = 1
    anneal_times: int = 10
    end_teacher_epochs: int = 150

    save_every: int = 100
    num_workers: int = 8
    device: str = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    @classmethod
    def from_json(cls, path: str) -> "TrainConfig":
        with open(path) as f:
            data = json.load(f)
        data.pop("device", None)  # resolved at runtime
        data.pop("resume", None)  # runtime argument
        return cls(**data)

    def to_json(self, path) -> None:
        d = asdict(self)
        d.pop("resume", None)
        with open(path, "w") as f:
            json.dump(d, f, indent=2)
