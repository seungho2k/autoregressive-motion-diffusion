import sys

import numpy as np
import torch
import rerun as rr

from dataset.bvh import BVH
from dataset.features import _collect_joints, _forward_kinematics
from dataset.normalize import MotionStats

# Indices into the flat feature vector
_ROOT_LV = slice(0, 2)
_ROOT_AV = slice(2, 3)
_J = 22
_JP_START = 3
_JP_END = _JP_START + _J * 3


def get_bone_connections(bvh: BVH) -> list[tuple[int, int]]:
    """Return (parent_idx, child_idx) pairs from the BVH hierarchy."""
    joints = _collect_joints(bvh.root)
    name_to_idx = {j.name: i for i, j in enumerate(joints)}

    connections = []

    def traverse(node, parent_idx):
        idx = name_to_idx[node.name]
        if parent_idx is not None:
            connections.append((parent_idx, idx))
        for child in node.children:
            traverse(child, idx)

    traverse(bvh.root, None)
    return connections


def decode_positions(
    motion: torch.Tensor, stats: MotionStats
) -> np.ndarray:
    """
    Extract and denormalize joint positions from a (T, D) feature tensor.
    Returns (T, J, 3).
    """
    jp = motion[:, _JP_START:_JP_END].numpy()  # (T, J*3)
    mean = stats.joint_positions.mean.reshape(1, -1)  # (1, J*3)
    std = stats.joint_positions.std.reshape(1, -1)
    jp = jp * std + mean
    return jp.reshape(len(motion), _J, 3)


def visualize(generated_pt: str, bvh_path: str) -> None:
    data = torch.load(generated_pt, map_location="cpu", weights_only=False)
    motion: torch.Tensor = data["motion"]
    stats: MotionStats = data["stats"]

    bvh = BVH(bvh_path)
    bones = get_bone_connections(bvh)
    joints = _collect_joints(bvh.root)
    joint_names = [j.name for j in joints]

    positions = decode_positions(motion, stats)  # (T, J, 3)

    rr.init("motion", spawn=True)

    for f, pos in enumerate(positions):
        rr.set_time("frame", sequence=f)

        pos = pos[:, [0, 2, 1]]  # swap Y/Z: BVH Y-up -> Rerun Z-up

        rr.log(
            "skeleton/joints",
            rr.Points3D(
                pos,
                labels=joint_names,
                radii=0.02,
            ),
        )

        bone_starts = np.array([pos[p] for p, _ in bones])
        bone_ends = np.array([pos[c] for _, c in bones])
        rr.log(
            "skeleton/bones",
            rr.LineStrips3D(
                [np.stack([s, e]) for s, e in zip(bone_starts, bone_ends)],
            ),
        )


def visualize_bvh(bvh_path: str) -> None:
    bvh = BVH(bvh_path)
    bones = get_bone_connections(bvh)
    joint_names, positions, _ = _forward_kinematics(bvh)  # (T, J, 3)

    rr.init("motion_bvh", spawn=True)

    for f, pos in enumerate(positions):
        rr.set_time("frame", sequence=f)

        pos = pos[:, [0, 2, 1]]  # swap Y/Z: BVH Y-up -> Rerun Z-up

        rr.log(
            "skeleton/joints",
            rr.Points3D(pos, labels=joint_names, radii=0.02),
        )

        bone_starts = np.array([pos[p] for p, _ in bones])
        bone_ends = np.array([pos[c] for _, c in bones])
        rr.log(
            "skeleton/bones",
            rr.LineStrips3D(
                [np.stack([s, e]) for s, e in zip(bone_starts, bone_ends)],
            ),
        )


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 1 and args[0].endswith(".bvh"):
        visualize_bvh(args[0])
    else:
        pt = args[0] if args else "generated.pt"
        bvh = args[1] if len(args) > 1 else (
            "./data/lafan1/walk1_subject1.bvh"
        )
        visualize(pt, bvh)
