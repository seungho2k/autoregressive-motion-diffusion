import sys

import torch

from dataset.cache import load_cache
from dataset.motion_dataset import MotionDataset
from diffusion import DDPM
from model.denoiser import MLPDenoiser
from train import TrainConfig


def load_model(
    ckpt_path: str, feature_dim: int, device: str
) -> tuple[MLPDenoiser, TrainConfig]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg: TrainConfig = ckpt["config"]
    model = MLPDenoiser(
        feature_dim=feature_dim,
        time_emb_dim=cfg.time_emb_dim,
        hidden=cfg.hidden,
        n_layers=cfg.n_layers,
    ).to(device)
    # Prefer EMA weights if available
    state = ckpt.get("ema_model") or ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model, cfg


def generate(
    ckpt_path: str,
    n_frames: int = 120,
    seed_clip: int = 0,
    seed_frame: int = 0,
) -> tuple[torch.Tensor, object]:
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    ds = MotionDataset("./data/cache")
    model, cfg = load_model(ckpt_path, ds.feature_dim, device)
    ddpm = DDPM(cfg.diffusion_steps).to(device)

    # Seed from a real frame
    x_prev = ds.x_prev[seed_frame].unsqueeze(0).to(device)

    frames = [x_prev]
    for i in range(n_frames):
        x_next = ddpm.sample_frame(model, x_prev)
        frames.append(x_next)
        x_prev = x_next
        if (i + 1) % 10 == 0:
            print(f"  generated {i + 1}/{n_frames} frames")

    motion = torch.cat(frames, dim=0).cpu()  # (n_frames+1, feature_dim)
    return motion, ds.stats


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/ckpt_0500.pt"
    motion, stats = generate(ckpt, n_frames=1200)
    torch.save({"motion": motion, "stats": stats}, "generated.pt")
    print(f"Saved generated.pt  shape={tuple(motion.shape)}")
