from pathlib import Path

import numpy as np
from tqdm import tqdm

from .bvh import BVH
from .features import MotionFeatures, extract_features
from .normalize import MotionStats, compute_stats, normalize

# Heading correction: aligns local X axis with character forward direction.
_ROOT_ROT_OFFSET: dict[str, float] = {
    "lafan1": -90.0,
    "100style": 180.0,
}


def build_cache(bvh_dir: str | Path, cache_dir: str | Path, dataset: str = "") -> None:
    bvh_dir = Path(bvh_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    bvh_files = sorted(p for p in bvh_dir.rglob("*.bvh") if p.suffix == ".bvh")
    if not bvh_files:
        raise FileNotFoundError(f"No BVH files found in {bvh_dir}")

    rot_offset = _ROOT_ROT_OFFSET.get(dataset, 0.0)
    label = dataset if dataset else bvh_dir.name
    clips: list[tuple[str, MotionFeatures]] = []
    for path in tqdm(bvh_files, desc=f"Extracting [{label}]", unit="file"):
        clips.append((path.stem, extract_features(BVH(str(path)), rot_offset)))

    stats = compute_stats([f for _, f in clips])
    stats.save(cache_dir / "stats.npz")

    for name, features in tqdm(clips, desc=f"Saving [{label}]", unit="clip"):
        normed = normalize(features, stats)
        np.savez(
            cache_dir / f"{name}.npz",
            root_linear_velocity=normed.root_linear_velocity,
            root_angular_velocity=normed.root_angular_velocity,
            joint_positions=normed.joint_positions,
            joint_velocities=normed.joint_velocities,
            joint_orientations=normed.joint_orientations,
            joint_names=np.array(normed.joint_names),
            frame_time=normed.frame_time,
        )

    print(f"Done: {len(clips)} clips from {bvh_dir} to {cache_dir}")


def load_cache(
    cache_dir: str | Path,
) -> tuple[list[MotionFeatures], MotionStats]:
    cache_dir = Path(cache_dir)
    stats = MotionStats.load(cache_dir / "stats.npz")

    clips = []
    for path in sorted(cache_dir.glob("*.npz")):
        if path.name == "stats.npz":
            continue
        d = np.load(path)
        clips.append(
            MotionFeatures(
                root_linear_velocity=d["root_linear_velocity"],
                root_angular_velocity=d["root_angular_velocity"],
                joint_positions=d["joint_positions"],
                joint_velocities=d["joint_velocities"],
                joint_orientations=d["joint_orientations"],
                joint_names=d["joint_names"].tolist(),
                frame_time=float(d["frame_time"]),
            )
        )

    return clips, stats
