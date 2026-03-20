"""
Evaluate generated motion quality using metrics from the A-MDM paper.

Metrics:
  bone_error  : mean |generated_bone_length - ref_bone_length| across frames & bones (rigid constraint)
  jitter      : mean acceleration magnitude (smoothness)

Usage:
  uv run scripts/evaluate.py runs/.../generated.pt data/lafan1/walk1_subject1.bvh
"""

import argparse

import numpy as np
import torch

from dataset.bvh import BVH
from dataset.features import _collect_joints, _forward_kinematics
from dataset.normalize import MotionStats

# ── feature vector slices (must match motion_dataset.py) ─────────────────────
_ROOT_LV = slice(0, 2)
_ROOT_AV = slice(2, 3)
_J = 22
_JP_START = 3
_JP_END = _JP_START + _J * 3


# ── position decoding ─────────────────────────────────────────────────────────

def _decode_positions(motion: torch.Tensor, stats: MotionStats) -> np.ndarray:
    """Denormalize + integrate root velocity to recover world-space (T, J, 3)."""
    T = len(motion)

    rlv = motion[:, _ROOT_LV].numpy()
    rlv = rlv * stats.root_linear_velocity.std + stats.root_linear_velocity.mean

    rav = motion[:, _ROOT_AV].numpy()
    rav = (rav * stats.root_angular_velocity.std + stats.root_angular_velocity.mean)[:, 0]

    root_yaw = np.zeros(T)
    root_yaw[1:] = np.cumsum(rav[:-1])
    cy, sy = np.cos(root_yaw), np.sin(root_yaw)

    vwx = cy * rlv[:, 0] - sy * rlv[:, 1]
    vwz = sy * rlv[:, 0] + cy * rlv[:, 1]
    root_x = np.zeros(T)
    root_z = np.zeros(T)
    root_x[1:] = np.cumsum(vwx[:-1])
    root_z[1:] = np.cumsum(vwz[:-1])

    jp = motion[:, _JP_START:_JP_END].numpy()
    mean = stats.joint_positions.mean.reshape(1, -1)
    std  = stats.joint_positions.std.reshape(1, -1)
    jp = (jp * std + mean).reshape(T, _J, 3)

    world_x = cy[:, None] * jp[:, :, 0] - sy[:, None] * jp[:, :, 2] + root_x[:, None]
    world_y = jp[:, :, 1]
    world_z = sy[:, None] * jp[:, :, 0] + cy[:, None] * jp[:, :, 2] + root_z[:, None]

    return np.stack([world_x, world_y, world_z], axis=-1)  # (T, J, 3)


# ── bone helpers ──────────────────────────────────────────────────────────────

def _get_bones(bvh: BVH) -> list[tuple[int, int]]:
    joints = _collect_joints(bvh.root)
    name_to_idx = {j.name: i for i, j in enumerate(joints)}
    bones = []
    def _traverse(node, parent_idx):
        idx = name_to_idx[node.name]
        if parent_idx is not None:
            bones.append((parent_idx, idx))
        for child in node.children:
            _traverse(child, idx)
    _traverse(bvh.root, None)
    return bones


def _bone_lengths(positions: np.ndarray, bones: list[tuple[int, int]]) -> np.ndarray:
    """Returns (n_bones, T)."""
    lengths = np.zeros((len(bones), positions.shape[0]))
    for i, (p, c) in enumerate(bones):
        lengths[i] = np.linalg.norm(positions[:, p] - positions[:, c], axis=-1)
    return lengths


# ── metrics ───────────────────────────────────────────────────────────────────

def bone_error(positions: np.ndarray, ref_lengths: np.ndarray,
               bones: list[tuple[int, int]]) -> float:
    """
    Rigid constraint error (A-MDM paper: compute_rigid_diff).
    Mean absolute deviation of bone lengths from reference lengths.
    ref_lengths: (n_bones,) mean lengths from ground-truth BVH.
    """
    gen_lengths = _bone_lengths(positions, bones)          # (n_bones, T)
    err = np.abs(gen_lengths - ref_lengths[:, None])       # (n_bones, T)
    return float(err.mean())



def jitter(positions: np.ndarray) -> float:
    """Mean acceleration magnitude (second finite difference over time)."""
    acc = np.diff(positions, n=2, axis=0)                  # (T-2, J, 3)
    return float(np.linalg.norm(acc, axis=-1).mean())


# ── main ──────────────────────────────────────────────────────────────────────

def evaluate(generated_pt: str, bvh_path: str) -> None:
    data = torch.load(generated_pt, map_location="cpu", weights_only=False)
    motion: torch.Tensor = data["motion"]
    stats: MotionStats = data["stats"]

    bvh = BVH(bvh_path)
    bones = _get_bones(bvh)

    # Reference bone lengths from ground-truth BVH
    _, ref_pos, _ = _forward_kinematics(bvh)               # (T_ref, J, 3)
    ref_lengths = _bone_lengths(ref_pos, bones).mean(axis=-1)  # (n_bones,)

    pos = _decode_positions(motion, stats)                  # (T, J, 3)
    print(f"frames={motion.shape[0]}")

    print(f"\nBone error (rigid)  : {bone_error(pos, ref_lengths, bones):.4f} cm")
    print(f"Jittering           : {jitter(pos):.4f} cm/frame²")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("generated_pt", help="path to generated.pt")
    parser.add_argument("bvh", nargs="?", default="./data/lafan1/walk1_subject1.bvh",
                        help="reference BVH for bone topology and rest lengths")
    args = parser.parse_args()
    evaluate(args.generated_pt, args.bvh)
