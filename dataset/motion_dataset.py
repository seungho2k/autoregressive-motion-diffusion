import numpy as np
import torch
from torch.utils.data import Dataset

from .cache import load_cache
from .features import MotionFeatures
from .normalize import MotionStats


def _frame_to_tensor(clip: MotionFeatures, f: int) -> torch.Tensor:
    return torch.from_numpy(
        np.concatenate(
            [
                clip.root_linear_velocity[f],          # (2,)
                clip.root_angular_velocity[f : f + 1], # (1,)
                clip.joint_positions[f].reshape(-1),   # (J*3,)
                clip.joint_velocities[f].reshape(-1),  # (J*3,)
                clip.joint_orientations[f].reshape(-1),# (J*6,)
            ]
        )
    ).float()


def _clip_to_tensor(clip: MotionFeatures) -> torch.Tensor:
    """Convert all frames of a clip to a (T, feature_dim) tensor."""
    T = clip.n_frames
    return torch.from_numpy(
        np.concatenate(
            [
                clip.root_linear_velocity,          # (T, 2)
                clip.root_angular_velocity[:, None], # (T, 1)
                clip.joint_positions.reshape(T, -1),
                clip.joint_velocities.reshape(T, -1),
                clip.joint_orientations.reshape(T, -1),
            ],
            axis=-1,
        )
    ).float()


class MotionDataset(Dataset):
    """
    Returns consecutive frame pairs (x_prev, x_curr) for training.
    All data is pre-loaded into memory for fast access.
    """

    def __init__(self, cache_dir: str):
        clips, self.stats = load_cache(cache_dir)

        tensors = [_clip_to_tensor(c) for c in clips]
        self.feature_dim = tensors[0].shape[-1]

        prev = torch.cat([t[:-1] for t in tensors], dim=0)
        curr = torch.cat([t[1:] for t in tensors], dim=0)
        self.x_prev = prev
        self.x_curr = curr

    def __len__(self) -> int:
        return self.x_curr.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x_prev[idx], self.x_curr[idx]
