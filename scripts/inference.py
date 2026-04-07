from pathlib import Path

import torch
from tqdm import tqdm

from dataset.cache import load_cache
from dataset.motion_dataset import _clip_to_tensor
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
    n_sequences: int = 1,
) -> tuple[torch.Tensor, object, float]:
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    clips, stats = load_cache(cache_dir)
    frame_time = clips[0].frame_time
    # One seed frame per clip (first frame), avoids building all sliding windows
    seed_pool = [_clip_to_tensor(c)[0] for c in clips]
    feature_dim = seed_pool[0].shape[-1]

    model, cfg = load_model(ckpt_path, feature_dim, device)
    ddpm = DDPM(cfg.diffusion_steps).to(device)

    sample_fn = lambda x: ddpm.sample_frame(model, x)

    seed_indices = [
        seed_frame if seed_frame is not None
        else int(torch.randint(len(seed_pool), (1,)).item())
        for _ in range(n_sequences)
    ]
    print(f"Seed frames: {seed_indices}")

    # Stack all sequences into one batch: (n_sequences, D)
    x_prev = torch.stack([seed_pool[i] for i in seed_indices]).to(device)

    frames = [x_prev]
    for _ in tqdm(range(n_frames), desc=f"Generating {n_sequences} sequences", unit="frame"):
        x_next = sample_fn(x_prev)
        frames.append(x_next)
        x_prev = x_next

    # (T, n_sequences, D) -> (n_sequences, T, D)
    motions = torch.stack(frames, dim=0).permute(1, 0, 2).cpu()
    return motions, stats, frame_time


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--frames", type=int, default=60 * 60)
    parser.add_argument("--seed-frame", type=int, default=None)
    parser.add_argument("--dataset", choices=DATASETS.keys(), default="lafan1")
    parser.add_argument("--n", type=int, default=1)
    args = parser.parse_args()

    run_dir = _run_dir_from_ckpt(args.checkpoint)
    save_path = run_dir / "random_sampling.pt"

    motion, stats, frame_time = inference(
        args.checkpoint,
        DATASETS[args.dataset],
        n_frames=args.frames,
        seed_frame=args.seed_frame,
        n_sequences=args.n,
    )
    torch.save(
        {
            "motion": motion,
            "stats": stats,
            "frame_time": frame_time,
        },
        save_path,
    )
    print(f"Saved at {save_path} shape={tuple(motion.shape)}")
