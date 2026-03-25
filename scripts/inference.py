from pathlib import Path

import torch
from tqdm import tqdm

from dataset.motion_dataset import MotionDataset
from model.config import TrainConfig
from model.diffusion import DDPM
from model.denoiser import MLPDenoiser

DATASETS = {
    "lafan1": "data/cache/lafan1",
    "100style": "data/cache/100style",
}


def _run_dir_from_ckpt(ckpt_path: str) -> Path:
    p = Path(ckpt_path).resolve()
    if p.parent.name == "checkpoints":
        return p.parent.parent
    return p.parent


def load_model(
    ckpt_path: str, feature_dim: int, device: str
) -> tuple[MLPDenoiser, TrainConfig]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg: TrainConfig = ckpt["config"]
    model = MLPDenoiser(
        feature_dim=feature_dim,
        time_emb_dim=cfg.time_emb_dim,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
    ).to(device)
    state = ckpt.get("ema_model") or ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model, cfg


def inference(
    ckpt_path: str,
    cache_dir: str,
    n_frames: int = 30 * 60,
    seed_frame: int | None = None,
) -> tuple[torch.Tensor, object]:
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    ds = MotionDataset(cache_dir)
    model, cfg = load_model(ckpt_path, ds.feature_dim, device)
    ddpm = DDPM(cfg.diffusion_steps).to(device)

    sample_fn = lambda x: ddpm.sample_frame(model, x)

    if seed_frame is None:
        seed_frame = int(torch.randint(len(ds.x_prev), (1,)).item())
        print(f"Seed frame: {seed_frame}")
    x_prev = ds.x_prev[seed_frame].unsqueeze(0).to(device)

    frames = [x_prev]
    for _ in tqdm(range(n_frames), desc="Generating frames: ", unit="frame"):
        x_next = sample_fn(x_prev)
        frames.append(x_next)
        x_prev = x_next

    motion = torch.stack(frames, dim=0).squeeze(1).cpu()
    return motion, ds.stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="checkpoint path")
    parser.add_argument("--frames", type=int, default=30 * 60)
    parser.add_argument("--seed-frame", type=int, default=None)
    parser.add_argument("--dataset", choices=DATASETS.keys(), default="lafan1")
    args = parser.parse_args()

    run_dir = _run_dir_from_ckpt(args.checkpoint)
    save_path = run_dir / "random_sampling.pt"

    motion, stats = inference(
        args.checkpoint,
        DATASETS[args.dataset],
        n_frames=args.frames,
        seed_frame=args.seed_frame,
    )
    torch.save({"motion": motion, "stats": stats}, save_path)
    print(f"Saved at {save_path} shape={tuple(motion.shape)}")
