import numpy as np
import torch
from torch.utils.data import Dataset

from .cache import load_cache
from .features import MotionFeatures
from .normalize import MotionStats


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
    Returns sequences of (seq_len + 1) consecutive frames for training.
    seq[0] is x_prev (conditioning), seq[1:] are the targets.
    All data is pre-loaded into memory for fast access.
    """

    def __init__(self, cache_dir: str, seq_len: int = 4):
        clips, self.stats = load_cache(cache_dir)

        tensors = [_clip_to_tensor(c) for c in clips]
        self.feature_dim = tensors[0].shape[-1]
        self.seq_len = seq_len

        seqs = []
        for t in tensors:
            for i in range(len(t) - seq_len):
                seqs.append(t[i:i + seq_len + 1])
        self.seqs = torch.stack(seqs)  # (N, seq_len+1, feature_dim)

    @property
    def x_prev(self) -> torch.Tensor:
        return self.seqs[:, 0]

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.seqs[idx]
