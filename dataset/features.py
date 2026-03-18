from dataclasses import dataclass

import numpy as np

from .bvh import BVH
from .bvh_node import BVHNode


def _euler_zyx_to_matrix(z_deg: float, y_deg: float, x_deg: float) -> np.ndarray:
    """ZYX Euler angles (degrees) to 3x3 rotation matrix."""
    z, y, x = np.radians([z_deg, y_deg, x_deg])
    cz, sz = np.cos(z), np.sin(z)
    cy, sy = np.cos(y), np.sin(y)
    cx, sx = np.cos(x), np.sin(x)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return Rz @ Ry @ Rx


def _collect_joints(node: BVHNode) -> list[BVHNode]:
    """DFS-order list of all joints."""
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

        local_rot = _euler_zyx_to_matrix(
            val["Zrotation"], val["Yrotation"], val["Xrotation"]
        )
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


def extract_features(bvh: BVH) -> MotionFeatures:
    """Extract motion features from a parsed BVH object."""
    joint_names, positions, rotations = _forward_kinematics(bvh)
    T = positions.shape[0]
    root = 0  # DFS root is always index 0

    # Root yaw: for R_y(t), R[0,0]=cos(t) and R[0,2]=sin(t)
    root_rots = rotations[:, root]  # (T, 3, 3)
    root_yaw = np.arctan2(root_rots[:, 0, 2], root_rots[:, 0, 0])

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

    # Root planar velocity in local frame via forward differences (per frame, matching reference)
    root_xz = positions[:, root, [0, 2]]  # (T, 2)
    vel_world = np.zeros_like(root_xz)
    vel_world[1:] = root_xz[1:] - root_xz[:-1]
    root_linear_velocity = np.stack(
        [
            cy * vel_world[:, 0] + sy * vel_world[:, 1],
            -sy * vel_world[:, 0] + cy * vel_world[:, 1],
        ],
        axis=-1,
    )  # (T, 2)

    # Root angular velocity around Y via forward differences (per frame, matching reference)
    unwrapped_yaw = np.unwrap(root_yaw)
    root_angular_velocity = np.zeros(T)
    root_angular_velocity[1:] = unwrapped_yaw[1:] - unwrapped_yaw[:-1]

    # Joint positions: root xz zeroed, then rotated into local frame
    rel_pos = positions.copy()
    rel_pos[:, :, [0, 2]] -= positions[:, root, [0, 2]][:, np.newaxis, :]
    joint_positions = (R_yaw_inv[:, np.newaxis] @ rel_pos[..., np.newaxis])[
        ..., 0
    ]  # (T, J, 3)

    # Joint velocities in local frame via forward differences (per frame, matching reference)
    world_vel = np.zeros_like(positions)
    world_vel[1:] = positions[1:] - positions[:-1]
    joint_velocities = (R_yaw_inv[:, np.newaxis] @ world_vel[..., np.newaxis])[
        ..., 0
    ]  # (T, J, 3)

    # Joint orientations: local = R_yaw_inv @ R_world, stored as 6D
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
