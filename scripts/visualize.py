import numpy as np
import torch
import rerun as rr
import rerun.blueprint as rrb
from rerun.components import FillMode

from pathlib import Path

from dataset.bvh import BVH
from dataset.features import _collect_joints, _forward_kinematics
from dataset.motion_dataset import _clip_to_tensor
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


RADIUS = 3.0  # bone/joint radius in BVH world units


def bone_capsules_batched(
    bones: list[tuple[int, int]], positions: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized capsule geometry for all frames at once.

    positions: (T, J, 3) — display coordinate space
    Returns flattened (T*B,) arrays:
        lengths:      float32
        translations: (T*B, 3) float32  — capsule base at parent joint
        quaternions:  (T*B, 4) float32  — xyzw, aligns local +Z to bone direction
    """
    T = positions.shape[0]
    parents  = np.array([p for p, c in bones], dtype=np.int32)
    children = np.array([c for p, c in bones], dtype=np.int32)

    a    = positions[:, parents]   # (T, B, 3)
    b    = positions[:, children]  # (T, B, 3)
    diff = b - a                   # (T, B, 3)
    lengths = np.linalg.norm(diff, axis=-1)  # (T, B)

    Z = np.array([0.0, 0.0, 1.0])
    safe_len = np.where(lengths[..., np.newaxis] > 1e-6, lengths[..., np.newaxis], 1.0)
    d   = diff / safe_len          # (T, B, 3) unit direction
    dot = np.clip((d * Z).sum(-1), -1.0, 1.0)  # (T, B)

    # Default: identity quaternion [0, 0, 0, 1]
    quats = np.zeros((T, len(bones), 4), dtype=np.float32)
    quats[..., 3] = 1.0

    # 180° rotation around X when bone points opposite to Z
    flip = dot < -0.9999
    quats[flip] = [1.0, 0.0, 0.0, 0.0]

    # General case: axis-angle via cross product
    general = (lengths > 1e-6) & (dot > -0.9999) & (dot < 0.9999)
    if general.any():
        axis      = np.cross(Z, d)  # (T, B, 3)
        axis_norm = np.linalg.norm(axis, axis=-1, keepdims=True)
        axis      = axis / np.where(axis_norm > 1e-8, axis_norm, 1.0)
        half      = np.arccos(dot) / 2  # (T, B)
        quats[general, :3] = (axis * np.sin(half)[..., np.newaxis])[general]
        quats[general, 3]  = np.cos(half)[general]

    return (
        lengths.reshape(-1).astype(np.float32),
        a.reshape(-1, 3).astype(np.float32),
        quats.reshape(-1, 4),
    )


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
    rav = (rav * stats.root_angular_velocity.std + stats.root_angular_velocity.mean)[:, 0]

    # rlv[t] is in local frame at yaw[t] = yaw[t-1] + rav[t], so use new yaw.
    root_yaw = np.cumsum(rav)
    cy, sy = np.cos(root_yaw), np.sin(root_yaw)

    vwx = cy * rlv[:, 0] - sy * rlv[:, 1]
    vwz = sy * rlv[:, 0] + cy * rlv[:, 1]
    root_x = np.cumsum(vwx)
    root_z = np.cumsum(vwz)

    jp   = motion[:, 3:jp_end].numpy()
    mean = stats.joint_positions.mean.reshape(1, -1)
    std  = stats.joint_positions.std.reshape(1, -1)
    jp   = (jp * std + mean).reshape(T, J, 3)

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

    # rlv[t] is in local frame at yaw[t] = yaw[t-1] + rav[t], so use new yaw.
    root_yaw = np.cumsum(rav)
    cy, sy = np.cos(root_yaw), np.sin(root_yaw)

    vwx = cy * rlv[:, 0] - sy * rlv[:, 1]
    vwz = sy * rlv[:, 0] + cy * rlv[:, 1]
    root_x = np.cumsum(vwx)
    root_z = np.cumsum(vwz)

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

    R_local = _6d_to_matrix(jo)  # (T, J, 3, 3)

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


def _log_skeleton_batch(
    entity_prefix: str,
    positions: np.ndarray,
    bones: list[tuple[int, int]],
    times_arr: np.ndarray,
    color: list[int] | None = None,
) -> None:
    """Send all frames for one skeleton in a single send_columns call."""
    T, _, _ = positions.shape
    B = len(bones)
    rgba = np.array(color or [255, 255, 255, 255], dtype=np.uint8)

    lengths, translations, quats = bone_capsules_batched(bones, positions)
    fill_modes = np.array([FillMode.Solid] * (T * B))
    rr.send_columns(
        f"{entity_prefix}/bones",
        indexes=[rr.TimeColumn("time", duration=times_arr)],
        columns=rr.Capsules3D.columns(
            lengths=lengths,
            radii=np.full(T * B, RADIUS, dtype=np.float32),
            translations=translations,
            quaternions=quats,
            colors=np.tile(rgba, (T * B, 1)),
            fill_mode=fill_modes,
        ).partition(lengths=[B] * T),
    )


def visualize(generated_pt: str, bvh_path: str, mode: str = "position") -> None:
    data = torch.load(generated_pt, map_location="cpu", weights_only=False)
    motion: torch.Tensor = data["motion"]
    stats: MotionStats = data["stats"]
    frame_time: float = data.get("frame_time", 1 / 30)

    # Support old single-sequence format (T, D) -> (1, T, D)
    if motion.dim() == 2:
        motion = motion.unsqueeze(0)

    bvh = BVH(bvh_path)
    bones = get_bone_connections(bvh)

    all_positions = []
    for k in range(motion.shape[0]):
        if mode == "angle":
            pos = decode_positions_from_angles(motion[k], stats, bvh)
        else:
            pos = decode_positions(motion[k], stats)
        all_positions.append(pos)

    rr.init("motion")
    rr.serve_grpc(grpc_port=9876)
    rr.serve_web_viewer(web_port=9090, open_browser=False)

    rr.send_blueprint(rrb.Blueprint(rrb.Spatial3DView(background=[0, 0, 0, 255], eye_controls=rrb.EyeControls3D(look_target=(0.0, 0.0, 0.0)))))

    target: np.ndarray | None = data.get("target")
    if target is not None:
        # BVH (X, Z) -> Rerun (X, Z, 0) after Y/Z swap
        rr.log(
            "target",
            rr.Points3D(
                [[float(target[0]), float(target[1]), 0.0]],
                radii=RADIUS * 3,
                colors=[[255, 50, 50, 255]],
            ),
            static=True,
        )

    T = all_positions[0].shape[0]
    times_arr = np.arange(T, dtype=np.float64) * frame_time

    for k, positions in enumerate(all_positions):
        pos_rr = positions[:, :, [0, 2, 1]]  # swap Y/Z: BVH Y-up -> Rerun Z-up
        _log_skeleton_batch(f"skeleton_{k}", pos_rr, bones, times_arr)


def _align_bvh_to_origin(positions: np.ndarray, rotations: np.ndarray,
                          rot_offset_deg: float = 0.0) -> np.ndarray:
    """Normalize raw BVH positions to match the decode_positions reference frame.

    decode_positions always reconstructs with:
      - root XZ starting at origin
      - initial yaw = 0  (character facing +X in BVH space)
      - Y floored to 0

    We apply the same transforms to the raw BVH so both can be overlaid.
    """
    pos = positions.copy().astype(np.float64)

    # Floor Y
    pos[:, :, 1] -= np.min(pos[0, :, 1])

    # Translate XZ so root starts at origin
    pos[:, :, 0] -= pos[0, 0, 0]
    pos[:, :, 2] -= pos[0, 0, 2]

    # Rotate around Y to remove initial yaw (same formula as extract_features)
    R0 = rotations[0, 0]  # (3, 3) root rotation at frame 0
    initial_yaw = np.arctan2(R0[1, 0], R0[0, 0]) + np.radians(rot_offset_deg)
    cy, sy = np.cos(-initial_yaw), np.sin(-initial_yaw)
    x = pos[:, :, 0].copy()
    z = pos[:, :, 2].copy()
    pos[:, :, 0] = cy * x - sy * z
    pos[:, :, 2] = sy * x + cy * z

    return pos.astype(np.float32)


def visualize_cache(cache_dir: str, bvh_path: str, clip_name: str | None = None,
                    rot_offset_deg: float = 0.0) -> None:
    """Visualize a clip from the cache alongside its aligned raw BVH.

    cache (blue)  — decode_positions applied to the cached normalized features
    bvh   (white) — raw BVH FK, translated/rotated to the same reference frame

    If the two skeletons don't match, the bug is in feature extraction or
    the decode_positions round-trip, not the model.

    Use --rot-offset to match the dataset's _ROOT_ROT_OFFSET
    (100style → 180, lafan1 → -90).
    """
    cache_path = Path(cache_dir)
    stats = MotionStats.load(cache_path / "stats.npz")

    all_npz = sorted(p for p in cache_path.glob("*.npz") if p.name != "stats.npz")
    if not all_npz:
        raise FileNotFoundError(f"No clip files found in {cache_dir}")
    if clip_name is not None:
        matches = [p for p in all_npz if clip_name in p.stem]
        if not matches:
            raise FileNotFoundError(f"No clip matching '{clip_name}' in {cache_dir}")
        npz_path = matches[0]
    else:
        npz_path = all_npz[0]
    print(f"Cache clip: {npz_path.name}")

    from dataset.features import MotionFeatures
    d = np.load(npz_path)
    clip = MotionFeatures(
        root_linear_velocity=d["root_linear_velocity"],
        root_angular_velocity=d["root_angular_velocity"],
        joint_positions=d["joint_positions"],
        joint_velocities=d["joint_velocities"],
        joint_orientations=d["joint_orientations"],
        joint_names=d["joint_names"].tolist(),
        frame_time=float(d["frame_time"]),
    )
    print(f"  {clip.n_frames} frames  {clip.n_joints} joints  rot_offset={rot_offset_deg}°")

    motion = _clip_to_tensor(clip)
    frame_time = clip.frame_time

    bvh = BVH(bvh_path)
    bones = get_bone_connections(bvh)

    cache_pos = decode_positions(motion, stats)              # (T, J, 3)
    _, bvh_pos_raw, bvh_rots = _forward_kinematics(bvh)     # (T_bvh, J, 3/3/3)
    bvh_pos = _align_bvh_to_origin(bvh_pos_raw, bvh_rots, rot_offset_deg)

    T = min(cache_pos.shape[0], bvh_pos.shape[0])
    times_arr = np.arange(T, dtype=np.float64) * frame_time

    rr.init("cache_check")
    rr.serve_grpc(grpc_port=9876)
    rr.serve_web_viewer(web_port=9090, open_browser=False)

    rr.send_blueprint(rrb.Blueprint(rrb.Spatial3DView(background=[0, 0, 0, 255])))

    _log_skeleton_batch("cache", cache_pos[:T, :, [0, 2, 1]], bones, times_arr,
                        color=[100, 150, 255, 255])
    _log_skeleton_batch("bvh",   bvh_pos[:T, :, [0, 2, 1]],  bones, times_arr,
                        color=[255, 255, 255, 255])


def visualize_bvh(bvh_path: str) -> None:
    bvh = BVH(bvh_path)
    bones = get_bone_connections(bvh)
    _, positions, _ = _forward_kinematics(bvh)  # (T, J, 3)

    rr.init("motion_bvh")
    rr.serve_grpc(grpc_port=9876)
    rr.serve_web_viewer(web_port=9090, open_browser=False)

    rr.send_blueprint(rrb.Blueprint(rrb.Spatial3DView(background=[0, 0, 0, 255], eye_controls=rrb.EyeControls3D(look_target=(0.0, 0.0, 0.0)))))

    T = positions.shape[0]
    times_arr = np.arange(T, dtype=np.float64) * bvh.frame_time
    pos_rr = positions[:, :, [0, 2, 1]]  # swap Y/Z: BVH Y-up -> Rerun Z-up
    _log_skeleton_batch("skeleton", pos_rr, bones, times_arr)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help=".pt or .bvh file")
    parser.add_argument("--bvh", default="./data/lafan1/walk1_subject1.bvh")
    parser.add_argument("--mode", choices=["position", "angle"], default="position")
    parser.add_argument("--cache", help="cache directory to visualize (e.g. data/cache/100style)")
    parser.add_argument("--clip", help="clip name filter for --cache mode (e.g. Angry_FW)")
    parser.add_argument("--rot-offset", type=float, default=0.0,
                        help="root rotation offset used when building this cache "
                             "(100style=180, lafan1=-90)")
    args = parser.parse_args()

    if args.cache:
        visualize_cache(args.cache, args.bvh, clip_name=args.clip,
                        rot_offset_deg=args.rot_offset)
    elif args.input and args.input.endswith(".bvh"):
        visualize_bvh(args.input)
    else:
        pt = args.input or INFERENCE_PATH
        visualize(pt, args.bvh, mode=args.mode)

    host = "seungho-pc.iptime.org"
    grpc_uri = f"rerun+http://{host}:9876/proxy"
    encoded = grpc_uri.replace("rerun+http://", "").replace("/", "%2F")
    print(f"http://{host}:9090/?url=rerun%2Bhttp%3A%2F%2F{encoded}")
    print("Press Ctrl+C to stop.")
    try:
        import time

        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
