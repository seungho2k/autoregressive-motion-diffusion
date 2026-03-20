import numpy as np
import torch
import rerun as rr

from dataset.bvh import BVH
from dataset.features import _collect_joints, _forward_kinematics
from dataset.normalize import MotionStats

INFERENCE_PATH = "data/inference/generated.pt"

# Indices into the flat feature vector
_ROOT_LV = slice(0, 2)
_ROOT_AV = slice(2, 3)
_J = 22
_JP_START = 3
_JP_END = _JP_START + _J * 3

BONE_THICKNESS = 4  # half-width of each bone box in metres


def _mat_to_quat(R: np.ndarray) -> list[float]:
    """3x3 rotation matrix to xyzw quaternion."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        return [(R[2,1]-R[1,2])*s, (R[0,2]-R[2,0])*s, (R[1,0]-R[0,1])*s, 0.25/s]
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = 2.0 * np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
        return [0.25*s, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s, (R[2,1]-R[1,2])/s]
    elif R[1,1] > R[2,2]:
        s = 2.0 * np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
        return [(R[0,1]+R[1,0])/s, 0.25*s, (R[1,2]+R[2,1])/s, (R[0,2]-R[2,0])/s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
        return [(R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, 0.25*s, (R[1,0]-R[0,1])/s]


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
            ref_up = world_up if abs(np.dot(fwd, world_up)) < 0.99 else np.array([1.0, 0.0, 0.0])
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


def decode_positions(
    motion: torch.Tensor, stats: MotionStats
) -> np.ndarray:
    """
    Extract and denormalize joint positions from a (T, D) feature tensor.
    Integrates root velocity/angular velocity to recover world-space positions.
    Returns (T, J, 3).
    """
    T = len(motion)

    # Denormalize root linear velocity (T, 2) — local frame xz, per-frame displacement
    rlv = motion[:, _ROOT_LV].numpy()
    rlv = rlv * stats.root_linear_velocity.std + stats.root_linear_velocity.mean

    # Denormalize root angular velocity (T,) — yaw delta per frame
    rav = motion[:, _ROOT_AV].numpy()  # (T, 1)
    rav = (rav * stats.root_angular_velocity.std + stats.root_angular_velocity.mean)[
        :, 0
    ]

    # Integrate yaw: yaw[0]=0, yaw[t] = sum_{i<t} rav[i]
    root_yaw = np.zeros(T)
    root_yaw[1:] = np.cumsum(rav[:-1])
    cy, sy = np.cos(root_yaw), np.sin(root_yaw)

    # Rotate local displacement to world frame, then integrate root position
    # R_y(yaw) @ [rlv_x, rlv_z] = [cy*rlv_x - sy*rlv_z, sy*rlv_x + cy*rlv_z]
    vwx = cy * rlv[:, 0] - sy * rlv[:, 1]
    vwz = sy * rlv[:, 0] + cy * rlv[:, 1]
    root_x = np.zeros(T)
    root_z = np.zeros(T)
    root_x[1:] = np.cumsum(vwx[:-1])
    root_z[1:] = np.cumsum(vwz[:-1])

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

    positions = decode_positions(motion, stats)  # (T, J, 3)

    rr.init("motion")
    rr.save("motion.rrd")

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
    rr.save("motion.rrd")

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
    args = parser.parse_args()

    if args.input and args.input.endswith(".bvh"):
        visualize_bvh(args.input)
    else:
        pt = args.input or INFERENCE_PATH
        visualize(pt, args.bvh)
