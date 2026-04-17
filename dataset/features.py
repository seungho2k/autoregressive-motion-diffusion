from dataclasses import dataclass

import numpy as np

from .bvh import BVH
from .bvh_node import BVHNode


def _euler_to_matrix(channels: list[str], val: dict) -> np.ndarray:
    """Build a rotation matrix from BVH channel values respecting channel order.

    BVH uses intrinsic rotations applied in the order the channels are listed.
    Different datasets use different orders (e.g. lafan1: ZYX, 100style: YXZ),
    so we read the order from the node's channel list rather than hardcoding it.
    """
    R = np.eye(3)
    for ch in channels:
        angle = np.radians(val[ch])
        c, s = np.cos(angle), np.sin(angle)
        if ch == "Xrotation":
            Ri = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        elif ch == "Yrotation":
            Ri = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        else:  # Zrotation
            Ri = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        R = R @ Ri
    return R


def _collect_joints(node: BVHNode) -> list[BVHNode]:
    joints = [node]
    for child in node.children:
        joints.extend(_collect_joints(child))
    return joints


def _forward_kinematics(
    bvh: BVH,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """
    Compute world-space joint positions and rotations.

    Returns:
        joint_names : list[str], length J
        positions   : ndarray (T, J, 3)
        rotations   : ndarray (T, J, 3, 3)
    """
    joints = _collect_joints(bvh.root)
    joint_to_idx = {node: i for i, node in enumerate(joints)}
    T, J = bvh.n_frames, len(joints)

    positions = np.zeros((T, J, 3))
    rotations = np.zeros((T, J, 3, 3))

    def _fk(
        node: BVHNode,
        parent_pos: np.ndarray,
        parent_rot: np.ndarray,
        f: int,
    ):
        idx = joint_to_idx[node]
        val = {ch: node.channel_values[f][i] for i, ch in enumerate(node.channels)}

        if "Xposition" in val:
            world_pos = np.array([val["Xposition"], val["Yposition"], val["Zposition"]])
        else:
            world_pos = parent_pos + parent_rot @ np.array(node.offset)

        rot_channels = [c for c in node.channels if c.endswith("rotation")]
        local_rot = _euler_to_matrix(rot_channels, val)
        world_rot = parent_rot @ local_rot

        positions[f, idx] = world_pos
        rotations[f, idx] = world_rot

        for child in node.children:
            _fk(child, world_pos, world_rot, f)

    for f in range(T):
        _fk(bvh.root, np.zeros(3), np.eye(3), f)

    return [j.name for j in joints], positions, rotations


@dataclass
class MotionFeatures:
    """
    Extracted motion features from one BVH clip.

    Root features are in the character's local coordinate frame
    (Y-up, projected onto the ground plane).

    root_linear_velocity  : (T, 2)    planar (xz) velocity, local frame
    root_angular_velocity : (T,)      yaw rate around Y-axis (rad/s)
    joint_positions       : (T, J, 3) world positions, root xz zeroed
    joint_velocities      : (T, J, 3) velocities in local frame
    joint_orientations    : (T, J, 6) 6D rotation (first two cols of R)
    joint_names           : list[str], length J, DFS order
    frame_time            : float, seconds per frame
    """

    root_linear_velocity: np.ndarray
    root_angular_velocity: np.ndarray
    joint_positions: np.ndarray
    joint_velocities: np.ndarray
    joint_orientations: np.ndarray
    joint_names: list[str]
    frame_time: float

    @property
    def n_frames(self) -> int:
        return self.joint_positions.shape[0]

    @property
    def n_joints(self) -> int:
        return self.joint_positions.shape[1]

    def __repr__(self) -> str:
        T, J = self.n_frames, self.n_joints
        return (
            f"MotionFeatures(frames={T}, joints={J}, "
            f"dt={self.frame_time:.4f}s)\n"
            f"  root_linear_velocity  : "
            f"{self.root_linear_velocity.shape}\n"
            f"  root_angular_velocity : "
            f"{self.root_angular_velocity.shape}\n"
            f"  joint_positions       : {self.joint_positions.shape}\n"
            f"  joint_velocities      : {self.joint_velocities.shape}\n"
            f"  joint_orientations    : {self.joint_orientations.shape}"
        )


def extract_features(bvh: BVH, root_rot_offset_deg: float = 0.0) -> MotionFeatures:
    joint_names, positions, rotations = _forward_kinematics(bvh)
    T = positions.shape[0]
    root = 0

    # Floor the character: subtract initial minimum joint height so y=0 is ground level.
    y_floor = np.min(positions[0, :, 1])
    positions[:, :, 1] -= y_floor

    # Root yaw: for ZYX (Rz@Ry@Rx), R[0,0]=cz*cy and R[1,0]=sz*cy,
    # so arctan2(R[1,0], R[0,0]) = z (yaw around world Z/Y-up axis).
    # arctan2(R[0,2], R[0,0]) is unstable when yaw≈90° (R[0,0]≈0).
    root_rots = rotations[:, root]
    root_yaw = np.arctan2(root_rots[:, 1, 0], root_rots[:, 0, 0])
    root_yaw += np.radians(root_rot_offset_deg)

    # Inverse-yaw rotation matrix (T, 3, 3): rotates world -> local frame
    cy, sy = np.cos(root_yaw), np.sin(root_yaw)
    zeros, ones = np.zeros_like(cy), np.ones_like(cy)
    R_yaw_inv = np.stack(
        [
            np.stack([cy, zeros, sy], axis=-1),
            np.stack([zeros, ones, zeros], axis=-1),
            np.stack([-sy, zeros, cy], axis=-1),
        ],
        axis=-2,
    )  # (T, 3, 3) — transpose of R_y(yaw), i.e. R_y(-yaw)

    root_xz = positions[:, root, [0, 2]]
    vel_world = np.zeros_like(root_xz)
    vel_world[1:] = root_xz[1:] - root_xz[:-1]
    root_linear_velocity = np.stack(
        [
            cy * vel_world[:, 0] + sy * vel_world[:, 1],
            -sy * vel_world[:, 0] + cy * vel_world[:, 1],
        ],
        axis=-1,
    )  # (T, 2)

    unwrapped_yaw = np.unwrap(root_yaw)
    root_angular_velocity = np.zeros(T)
    root_angular_velocity[1:] = unwrapped_yaw[1:] - unwrapped_yaw[:-1]

    rel_pos = positions.copy()
    rel_pos[:, :, [0, 2]] -= positions[:, root, [0, 2]][:, np.newaxis, :]
    joint_positions = (R_yaw_inv[:, np.newaxis] @ rel_pos[..., np.newaxis])[
        ..., 0
    ]  # (T, J, 3)

    world_vel = np.zeros_like(positions)
    world_vel[1:] = positions[1:] - positions[:-1]
    joint_velocities = (R_yaw_inv[:, np.newaxis] @ world_vel[..., np.newaxis])[
        ..., 0
    ]  # (T, J, 3)

    # local rotation = R_yaw_inv @ R_world, stored as 6D (first two columns)
    local_rotations = R_yaw_inv[:, np.newaxis] @ rotations  # (T, J, 3, 3)
    joint_orientations = np.concatenate(
        [local_rotations[:, :, :, 0], local_rotations[:, :, :, 1]], axis=-1
    )  # (T, J, 6)

    return MotionFeatures(
        root_linear_velocity=root_linear_velocity,
        root_angular_velocity=root_angular_velocity,
        joint_positions=joint_positions,
        joint_velocities=joint_velocities,
        joint_orientations=joint_orientations,
        joint_names=joint_names,
        frame_time=bvh.frame_time,
    )
