import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from dataset.motion_dataset import MotionDataset
from dataset.normalize import MotionStats
from model.config import TrainConfig
from model.denoiser import MLPDenoiser
from model.diffusion import DDPM


DATASETS = {
    "lafan1": "data/cache/lafan1",
    "100style": "data/cache/100style",
}


def _run_dir_from_ckpt(ckpt_path: str) -> Path:
    p = Path(ckpt_path).resolve()
    return p.parent.parent if p.parent.name == "checkpoints" else p.parent


def _load_model(ckpt_path: str, feature_dim: int, device: str) -> tuple[MLPDenoiser, TrainConfig]:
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



def generate_task_multi(
    ckpt_path: str,
    cache_dir: str,
    num_paths: int = 10,
    max_frames: int = 2000,
    num_candidates: int = 100,
    target_radius: float = 700.0,
    reach_threshold: float = 15.0,
    seed_frame: int = 0,
    target: np.ndarray | None = None,
) -> tuple[list[torch.Tensor], MotionStats, float, np.ndarray]:
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    ds = MotionDataset(cache_dir)
    model, cfg = _load_model(ckpt_path, ds.feature_dim, device)
    ddpm = DDPM(cfg.diffusion_steps).to(device)

    if target is None:
        angle = np.random.uniform(0, 2 * np.pi)
        r = np.sqrt(np.random.uniform(0, 1)) * target_radius
        target = np.array([r * np.cos(angle), r * np.sin(angle)], dtype=np.float32)
    else:
        target = np.asarray(target, dtype=np.float32)
    print(f"Target (cm): {target}  distance: {np.linalg.norm(target):.1f} cm")
    print(f"Seed frame: {seed_frame}  paths: {num_paths}  candidates/step: {num_candidates}  reach: {reach_threshold} cm")

    P, N = num_paths, num_candidates
    rlv_std  = ds.stats.root_linear_velocity.std
    rlv_mean = ds.stats.root_linear_velocity.mean
    rav_std  = ds.stats.root_angular_velocity.std
    rav_mean = ds.stats.root_angular_velocity.mean

    x0 = ds.x_prev[seed_frame].to(device)
    # All paths start from the same seed: (P, D)
    x_prev = x0.unsqueeze(0).expand(P, -1).clone()

    yaws     = np.zeros(P, dtype=np.float64)
    root_xzs = np.zeros((P, 2), dtype=np.float32)
    done     = np.zeros(P, dtype=bool)
    frames: list[list[torch.Tensor]] = [[x0.unsqueeze(0).cpu()] for _ in range(P)]

    for f in tqdm(range(max_frames), desc=f"Generating {P} paths"):
        # Single model call for all P*N candidates
        x_batch = x_prev.unsqueeze(1).expand(-1, N, -1).reshape(P * N, -1)
        with torch.no_grad():
            candidates = ddpm.sample_frame(model, x_batch).reshape(P, N, -1)  # (P, N, D)

        cands_np = candidates.cpu().numpy()

        # Vectorized denorm + root step for all (P, N) candidates at once
        rlv = cands_np[:, :, :2] * rlv_std + rlv_mean                     # (P, N, 2)
        rav = (cands_np[:, :, 2:3] * rav_std + rav_mean)[:, :, 0]         # (P, N)

        # rlv[t] is in local frame at new yaw (yaw[t-1] + rav[t]), so rotate by new yaw.
        next_yaws = yaws[:, None] + rav                                     # (P, N)
        cy = np.cos(next_yaws)                                              # (P, N)
        sy = np.sin(next_yaws)
        dx = cy * rlv[:, :, 0] - sy * rlv[:, :, 1]                        # (P, N)
        dz = sy * rlv[:, :, 0] + cy * rlv[:, :, 1]
        next_xzs = root_xzs[:, None, :] + np.stack([dx, dz], axis=-1)     # (P, N, 2)
        dists = np.linalg.norm(next_xzs - target, axis=-1)                 # (P, N)

        best = np.argmin(dists, axis=-1)  # (P,)

        new_x_prev = []
        for p in range(P):
            b = best[p]
            x_next = candidates[p, b]
            new_x_prev.append(x_next)
            if not done[p]:
                yaws[p] = float(next_yaws[p, b]) % (2 * np.pi)
                root_xzs[p] = next_xzs[p, b]
                frames[p].append(x_next.unsqueeze(0).cpu())
                if np.linalg.norm(root_xzs[p] - target) < reach_threshold:
                    done[p] = True
                    print(f"  path {p + 1} reached at frame {f + 1}  pos={root_xzs[p]}")

        x_prev = torch.stack(new_x_prev)

        if done.all():
            break
    else:
        for p in range(P):
            if not done[p]:
                print(f"  path {p + 1} max frames reached  dist={np.linalg.norm(root_xzs[p] - target):.1f} cm")

    paths = [torch.cat(fs, dim=0) for fs in frames]
    return paths, ds.stats, ds.frame_time, target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--n", type=int, default=10, help="number of paths to generate")
    parser.add_argument("--frames", type=int, default=2000)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--radius", type=float, default=700.0)
    parser.add_argument("--reach", type=float, default=15.0)
    parser.add_argument("--dataset", choices=DATASETS.keys(), default="lafan1")
    parser.add_argument("--seed-frame", type=int, default=0)
    parser.add_argument("--target", type=float, nargs=2, metavar=("X", "Z"),
                        help="fixed target position in meters (overrides --radius)")
    args = parser.parse_args()

    target = np.array(args.target, dtype=np.float32) * 100.0 if args.target else None

    paths, stats, frame_time, target = generate_task_multi(
        args.checkpoint,
        DATASETS[args.dataset],
        num_paths=args.n,
        max_frames=args.frames,
        num_candidates=args.candidates,
        target_radius=args.radius,
        reach_threshold=args.reach,
        seed_frame=args.seed_frame,
        target=target,
    )

    run_dir = _run_dir_from_ckpt(args.checkpoint)
    save_path = run_dir / "target_reaching.pt"

    lengths = [p.shape[0] for p in paths]
    max_T = max(lengths)
    D = paths[0].shape[1]
    motion = torch.zeros(len(paths), max_T, D)
    _EPS = 1e-8
    rlv_zero = torch.from_numpy(
        -stats.root_linear_velocity.mean / (stats.root_linear_velocity.std + _EPS)
    )
    rav_zero = float(
        (-stats.root_angular_velocity.mean / (stats.root_angular_velocity.std + _EPS)).item()
    )
    for i, p in enumerate(paths):
        motion[i, : p.shape[0]] = p
        if p.shape[0] < max_T:
            held = p[-1].clone()
            held[0:2] = rlv_zero
            held[2] = rav_zero
            motion[i, p.shape[0] :] = held

    torch.save(
        {
            "motion": motion,
            "stats": stats,
            "frame_time": frame_time,
            "target": target,
        },
        save_path,
    )
    print(f"\nSaved at {save_path}")
    print(f"Path lengths: {lengths}  (min={min(lengths)} max={max(lengths)})")
