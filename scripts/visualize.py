import numpy as np
import torch
import rerun as rr

from dataset.bvh import BVH
from dataset.features import _collect_joints, _forward_kinematics
from dataset.normalize import MotionStats

INFERENCE_PATH = "data/inference/generated.pt"

_ROOT_LV = slice(0, 2)
_ROOT_AV = slice(2, 3)


def _feature_slices(D: int) -> tuple[int, int, int, int]:
    """Return (J, jp_end, jv_end, jo_end) for a feature vector of dimension D."""
    J = (D - 3) // 12
    jp_end = 3 + J * 3
    jv_end = jp_end + J * 3
    jo_end = jv_end + J * 6
    return J, jp_end, jv_end, jo_end


BONE_THICKNESS = 4  # half-width of each bone box in metres


def _mat_to_quat(R: np.ndarray) -> list[float]:
    """3x3 rotation matrix to xyzw quaternion."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        return [
            (R[2, 1] - R[1, 2]) * s,
            (R[0, 2] - R[2, 0]) * s,
            (R[1, 0] - R[0, 1]) * s,
            0.25 / s,
        ]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return [
            0.25 * s,
            (R[0, 1] + R[1, 0]) / s,
            (R[0, 2] + R[2, 0]) / s,
            (R[2, 1] - R[1, 2]) / s,
        ]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return [
            (R[0, 1] + R[1, 0]) / s,
            0.25 * s,
            (R[1, 2] + R[2, 1]) / s,
            (R[0, 2] - R[2, 0]) / s,
        ]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        return [
            (R[0, 2] + R[2, 0]) / s,
            (R[1, 2] + R[2, 1]) / s,
            0.25 * s,
            (R[1, 0] - R[0, 1]) / s,
        ]


def bone_boxes(
    bones: list[tuple[int, int]], pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (centers, half_sizes, quaternions) for Boxes3D, one box per bone.
    Uses a look-at rotation with fixed world-up to eliminate twist ambiguity.
    """
    centers, half_sizes, quats = [], [], []
    world_up = np.array([0.0, 0.0, 1.0])  # after Y/Z swap, Z is up in Rerun
    for p, c in bones:
        a, b = pos[p], pos[c]
        center = (a + b) / 2
        direction = b - a
        length = np.linalg.norm(direction)
        if length < 1e-6:
            quats.append([0.0, 0.0, 0.0, 1.0])
        else:
            fwd = direction / length  # bone axis → local Z
            ref_up = (
                world_up
                if abs(np.dot(fwd, world_up)) < 0.99
                else np.array([1.0, 0.0, 0.0])
            )
            right = np.cross(ref_up, fwd)
            right /= np.linalg.norm(right)
            up = np.cross(fwd, right)
            R = np.stack([right, up, fwd], axis=1)  # columns: X, Y, Z axes
            quats.append(_mat_to_quat(R))
        centers.append(center)
        half_sizes.append([BONE_THICKNESS, BONE_THICKNESS, length / 2])
    return np.array(centers), np.array(half_sizes), np.array(quats)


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


def decode_positions(motion: torch.Tensor, stats: MotionStats) -> np.ndarray:
    """Denormalize + integrate root velocity to recover world-space positions. Returns (T, J, 3)."""
    T, D = motion.shape
    J, jp_end, _, _ = _feature_slices(D)

    rlv = motion[:, _ROOT_LV].numpy()
    rlv = rlv * stats.root_linear_velocity.std + stats.root_linear_velocity.mean

    rav = motion[:, _ROOT_AV].numpy()
    rav = (rav * stats.root_angular_velocity.std + stats.root_angular_velocity.mean)[
        :, 0
    ]

    # yaw[t] = sum_{i<t} rav[i]
    root_yaw = np.zeros(T)
    root_yaw[1:] = np.cumsum(rav[:-1])
    cy, sy = np.cos(root_yaw), np.sin(root_yaw)

    vwx = cy * rlv[:, 0] - sy * rlv[:, 1]
    vwz = sy * rlv[:, 0] + cy * rlv[:, 1]
    root_x = np.zeros(T)
    root_z = np.zeros(T)
    root_x[1:] = np.cumsum(vwx[:-1])
    root_z[1:] = np.cumsum(vwz[:-1])

    jp = motion[:, 3:jp_end].numpy()
    mean = stats.joint_positions.mean.reshape(1, -1)
    std = stats.joint_positions.std.reshape(1, -1)
    jp = (jp * std + mean).reshape(T, J, 3)

    world_x = cy[:, None] * jp[:, :, 0] - sy[:, None] * jp[:, :, 2] + root_x[:, None]
    world_y = jp[:, :, 1]
    world_z = sy[:, None] * jp[:, :, 0] + cy[:, None] * jp[:, :, 2] + root_z[:, None]

    return np.stack([world_x, world_y, world_z], axis=-1)  # (T, J, 3)


def _6d_to_matrix(r6d: np.ndarray) -> np.ndarray:
    """(..., 6) 6D rotation to (..., 3, 3) rotation matrix via Gram-Schmidt."""
    a0 = r6d[..., 0:3]
    a1 = r6d[..., 3:6]
    b0 = a0 / (np.linalg.norm(a0, axis=-1, keepdims=True) + 1e-8)
    b1 = a1 - (b0 * a1).sum(-1, keepdims=True) * b0
    b1 = b1 / (np.linalg.norm(b1, axis=-1, keepdims=True) + 1e-8)
    b2 = np.cross(b0, b1)
    return np.stack([b0, b1, b2], axis=-1)  # columns → (..., 3, 3)


def get_skeleton(bvh: BVH) -> tuple[list[int | None], np.ndarray]:
    """Return (parent_indices, offsets) for all joints in DFS order."""
    joints = _collect_joints(bvh.root)
    name_to_idx = {j.name: i for i, j in enumerate(joints)}
    parent_indices: list[int | None] = [None] * len(joints)
    offsets = np.zeros((len(joints), 3))

    def traverse(node, parent_idx):
        idx = name_to_idx[node.name]
        parent_indices[idx] = parent_idx
        offsets[idx] = node.offset
        for child in node.children:
            traverse(child, idx)

    traverse(bvh.root, None)
    return parent_indices, offsets


def decode_positions_from_angles(
    motion: torch.Tensor, stats: MotionStats, bvh: BVH
) -> np.ndarray:
    """
    Reconstruct world-space positions via FK from joint orientations.
    Root XZ from integrated velocity; root Y from the joint_positions feature.
    Returns (T, J, 3).
    """
    T, D = motion.shape
    J, jp_end, jv_end, jo_end = _feature_slices(D)

    rlv = motion[:, _ROOT_LV].numpy()
    rlv = rlv * stats.root_linear_velocity.std + stats.root_linear_velocity.mean
    rav = (
        motion[:, _ROOT_AV].numpy() * stats.root_angular_velocity.std
        + stats.root_angular_velocity.mean
    )[:, 0]

    root_yaw = np.zeros(T)
    root_yaw[1:] = np.cumsum(rav[:-1])
    cy, sy = np.cos(root_yaw), np.sin(root_yaw)

    vwx = cy * rlv[:, 0] - sy * rlv[:, 1]
    vwz = sy * rlv[:, 0] + cy * rlv[:, 1]
    root_x = np.zeros(T)
    root_z = np.zeros(T)
    root_x[1:] = np.cumsum(vwx[:-1])
    root_z[1:] = np.cumsum(vwz[:-1])

    jp_raw = motion[:, 3:jp_end].numpy()
    jp = (
        jp_raw * stats.joint_positions.std.reshape(1, -1)
        + stats.joint_positions.mean.reshape(1, -1)
    ).reshape(T, J, 3)
    root_y = jp[:, 0, 1]

    jo = (
        motion[:, jv_end:jo_end].numpy() * stats.joint_orientations.std.reshape(1, -1)
        + stats.joint_orientations.mean.reshape(1, -1)
    ).reshape(T, J, 6)

    R_local = _6d_to_matrix(jo)  # (T, J, 3, 3) in local yaw frame

    zeros, ones = np.zeros(T), np.ones(T)
    R_yaw = np.stack(
        [
            np.stack([cy, zeros, -sy], axis=-1),
            np.stack([zeros, ones, zeros], axis=-1),
            np.stack([sy, zeros, cy], axis=-1),
        ],
        axis=-2,
    )  # (T, 3, 3)

    R_world = R_yaw[:, np.newaxis] @ R_local  # (T, J, 3, 3)

    parent_indices, offsets = get_skeleton(bvh)
    J = len(parent_indices)
    positions = np.zeros((T, J, 3))
    positions[:, 0] = np.stack([root_x, root_y, root_z], axis=-1)

    for j in range(1, J):
        p = parent_indices[j]
        positions[:, j] = positions[:, p] + (R_world[:, p] @ offsets[j])

    return positions  # (T, J, 3)


def visualize(generated_pt: str, bvh_path: str, mode: str = "position") -> None:
    data = torch.load(generated_pt, map_location="cpu", weights_only=False)
    motion: torch.Tensor = data["motion"]
    stats: MotionStats = data["stats"]

    bvh = BVH(bvh_path)
    bones = get_bone_connections(bvh)
    joints = _collect_joints(bvh.root)
    joint_names = [j.name for j in joints]

    if mode == "angle":
        positions = decode_positions_from_angles(motion, stats, bvh)
    else:
        positions = decode_positions(motion, stats)  # (T, J, 3)

    rr.init("motion")
    rr.serve_grpc(grpc_port=9876)
    rr.serve_web_viewer(web_port=9090, open_browser=False)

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

        centers, half_sizes, quats = bone_boxes(bones, pos)
        rr.log(
            "skeleton/bones",
            rr.Boxes3D(
                centers=centers,
                half_sizes=half_sizes,
                quaternions=[rr.Quaternion(xyzw=q) for q in quats],
                fill_mode="solid",
                colors=[255, 255, 255, 255],
            ),
        )


def visualize_bvh(bvh_path: str) -> None:
    bvh = BVH(bvh_path)
    bones = get_bone_connections(bvh)
    joint_names, positions, _ = _forward_kinematics(bvh)  # (T, J, 3)

    rr.init("motion_bvh")
    rr.serve_grpc(grpc_port=9876)
    rr.serve_web_viewer(web_port=9090, open_browser=False)

    for f, pos in enumerate(positions):
        rr.set_time("frame", sequence=f)

        pos = pos[:, [0, 2, 1]]  # swap Y/Z: BVH Y-up -> Rerun Z-up

        rr.log(
            "skeleton/joints",
            rr.Points3D(pos, labels=joint_names, radii=0.02),
        )

        centers, half_sizes, quats = bone_boxes(bones, pos)
        rr.log(
            "skeleton/bones",
            rr.Boxes3D(
                centers=centers,
                half_sizes=half_sizes,
                quaternions=[rr.Quaternion(xyzw=q) for q in quats],
                fill_mode="solid",
                colors=[255, 255, 255, 255],
            ),
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", help=".pt or .bvh file")
    parser.add_argument("bvh", nargs="?", default="./data/lafan1/walk1_subject1.bvh")
    parser.add_argument("--mode", choices=["position", "angle"], default="position")
    args = parser.parse_args()

    if args.input and args.input.endswith(".bvh"):
        visualize_bvh(args.input)
    else:
        pt = args.input or INFERENCE_PATH
        visualize(pt, args.bvh, mode=args.mode)

    host = "seungho-pc.iptime.org"
    grpc_uri = f"rerun+http://{host}:9876/proxy"
    encoded = grpc_uri.replace("rerun+http://", "").replace("/", "%2F")
    print(f"Open: http://{host}:9090/?url=rerun%2Bhttp%3A%2F%2F{encoded}")
    print("Press Ctrl+C to stop.")
    try:
        import time

        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
