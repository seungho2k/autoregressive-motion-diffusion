from pathlib import Path

import numpy as np

from .bvh import BVH
from .features import MotionFeatures, extract_features
from .normalize import MotionStats, compute_stats, normalize


def build_cache(bvh_dir: str | Path, cache_dir: str | Path) -> None:
    """
    Extract, normalize, and cache features for all BVH files.

    Writes one .npz per clip and a stats.npz to cache_dir.
    """
    bvh_dir = Path(bvh_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    bvh_files = sorted(bvh_dir.glob("*.bvh"))
    if not bvh_files:
        raise FileNotFoundError(f"No BVH files found in {bvh_dir}")

    print(f"Processing {len(bvh_files)} files...")
    clips: list[tuple[str, MotionFeatures]] = []
    for path in bvh_files:
        clips.append((path.stem, extract_features(BVH(str(path)))))
        print(f"  {path.name}")

    stats = compute_stats([f for _, f in clips])
    stats.save(cache_dir / "stats.npz")

    for name, features in clips:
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

    print(f"Cached {len(clips)} clips to {cache_dir}")


def load_cache(
    cache_dir: str | Path,
) -> tuple[list[MotionFeatures], MotionStats]:
    """Load all cached clips and normalization stats."""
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
