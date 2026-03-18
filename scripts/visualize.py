import sys

import numpy as np
import torch
import rerun as rr

from dataset.bvh import BVH
from dataset.features import _collect_joints, _forward_kinematics
from dataset.normalize import MotionStats

INFERENCE_PATH = "data/inference/generated.pt"
RERUN_URL = "rerun+http://192.168.0.30:9876/proxy"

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
    motion: torch.Tensor, stats: MotionStats, frame_time: float
) -> np.ndarray:
    """
    Extract and denormalize joint positions from a (T, D) feature tensor.
    Integrates root velocity/angular velocity to recover world-space positions.
    Returns (T, J, 3).
    """
    T = len(motion)
    dt = frame_time

    # Denormalize root linear velocity (T, 2) — local frame xz
    rlv = motion[:, _ROOT_LV].numpy()
    rlv = rlv * stats.root_linear_velocity.std + stats.root_linear_velocity.mean

    # Denormalize root angular velocity (T,) — yaw rate rad/s
    rav = motion[:, _ROOT_AV].numpy()  # (T, 1)
    rav = (rav * stats.root_angular_velocity.std + stats.root_angular_velocity.mean)[
        :, 0
    ]

    # Integrate yaw: yaw[0]=0, yaw[t] = sum_{i<t} rav[i]*dt
    root_yaw = np.zeros(T)
    root_yaw[1:] = np.cumsum(rav[:-1] * dt)
    cy, sy = np.cos(root_yaw), np.sin(root_yaw)

    # Rotate local velocity to world frame, then integrate root position
    # R_y(yaw) @ [rlv_x, rlv_z] = [cy*rlv_x - sy*rlv_z, sy*rlv_x + cy*rlv_z]
    vwx = cy * rlv[:, 0] - sy * rlv[:, 1]
    vwz = sy * rlv[:, 0] + cy * rlv[:, 1]
    root_x = np.zeros(T)
    root_z = np.zeros(T)
    root_x[1:] = np.cumsum(vwx[:-1] * dt)
    root_z[1:] = np.cumsum(vwz[:-1] * dt)

    # Denormalize local-frame joint positions (T, J, 3)
    jp = motion[:, _JP_START:_JP_END].numpy()  # (T, J*3)
    mean = stats.joint_positions.mean.reshape(1, -1)
    std = stats.joint_positions.std.reshape(1, -1)
    jp = (jp * std + mean).reshape(T, _J, 3)

    # Rotate joints from local frame to world frame and add root offset
    # R_y(yaw) @ [x, y, z] = [cy*x - sy*z, y, sy*x + cy*z]
    world_x = cy[:, None] * jp[:, :, 0] - sy[:, None] * jp[:, :, 2] + root_x[:, None]
    world_y = jp[:, :, 1]
    world_z = sy[:, None] * jp[:, :, 0] + cy[:, None] * jp[:, :, 2] + root_z[:, None]

    return np.stack([world_x, world_y, world_z], axis=-1)  # (T, J, 3)


def visualize(generated_pt: str, bvh_path: str) -> None:
    data = torch.load(generated_pt, map_location="cpu", weights_only=False)
    motion: torch.Tensor = data["motion"]
    stats: MotionStats = data["stats"]

    bvh = BVH(bvh_path)
    bones = get_bone_connections(bvh)
    joints = _collect_joints(bvh.root)
    joint_names = [j.name for j in joints]

    positions = decode_positions(motion, stats, bvh.frame_time)  # (T, J, 3)

    rr.init("motion")
    rr.connect_grpc(RERUN_URL)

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

    rr.init("motion_bvh")
    rr.connect_grpc(RERUN_URL)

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
        pt = args[0] if args else INFERENCE_PATH
        bvh = args[1] if len(args) > 1 else "./data/lafan1/walk1_subject1.bvh"
        visualize(pt, bvh)
