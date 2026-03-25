from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import MotionFeatures

_EPS = 1e-8


@dataclass
class FeatureStat:
    mean: np.ndarray
    std: np.ndarray

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / (self.std + _EPS)

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean


@dataclass
class MotionStats:
    root_linear_velocity: FeatureStat
    root_angular_velocity: FeatureStat
    joint_positions: FeatureStat
    joint_velocities: FeatureStat
    joint_orientations: FeatureStat

    def save(self, path: str | Path) -> None:
        np.savez(
            path,
            rlv_mean=self.root_linear_velocity.mean,
            rlv_std=self.root_linear_velocity.std,
            rav_mean=self.root_angular_velocity.mean,
            rav_std=self.root_angular_velocity.std,
            jp_mean=self.joint_positions.mean,
            jp_std=self.joint_positions.std,
            jv_mean=self.joint_velocities.mean,
            jv_std=self.joint_velocities.std,
            jo_mean=self.joint_orientations.mean,
            jo_std=self.joint_orientations.std,
        )

    @classmethod
    def load(cls, path: str | Path) -> "MotionStats":
        d = np.load(path)
        return cls(
            root_linear_velocity=FeatureStat(d["rlv_mean"], d["rlv_std"]),
            root_angular_velocity=FeatureStat(d["rav_mean"], d["rav_std"]),
            joint_positions=FeatureStat(d["jp_mean"], d["jp_std"]),
            joint_velocities=FeatureStat(d["jv_mean"], d["jv_std"]),
            joint_orientations=FeatureStat(d["jo_mean"], d["jo_std"]),
        )


def compute_stats(clips: list[MotionFeatures]) -> MotionStats:
    def stat(arrays) -> FeatureStat:
        # Welford's online algorithm — O(1) memory per feature
        n = 0
        mean = np.zeros(1, dtype=np.float64)
        M2 = np.zeros(1, dtype=np.float64)
        for x in arrays:
            x = x.astype(np.float64)
            if n == 0:
                mean = np.zeros(x.shape[1:], dtype=np.float64)
                M2 = np.zeros(x.shape[1:], dtype=np.float64)
            for row in x:
                n += 1
                delta = row - mean
                mean += delta / n
                M2 += delta * (row - mean)
        return FeatureStat(
            mean=mean.astype(np.float32),
            std=np.sqrt(M2 / n).astype(np.float32),
        )

    return MotionStats(
        root_linear_velocity=stat(c.root_linear_velocity for c in clips),
        root_angular_velocity=stat(
            c.root_angular_velocity[:, np.newaxis] for c in clips
        ),
        joint_positions=stat(c.joint_positions for c in clips),
        joint_velocities=stat(c.joint_velocities for c in clips),
        joint_orientations=stat(c.joint_orientations for c in clips),
    )


def normalize(features: MotionFeatures, stats: MotionStats) -> MotionFeatures:
    return MotionFeatures(
        root_linear_velocity=stats.root_linear_velocity.normalize(
            features.root_linear_velocity
        ),
        root_angular_velocity=stats.root_angular_velocity.normalize(
            features.root_angular_velocity[:, np.newaxis]
        )[:, 0],
        joint_positions=stats.joint_positions.normalize(features.joint_positions),
        joint_velocities=stats.joint_velocities.normalize(features.joint_velocities),
        joint_orientations=stats.joint_orientations.normalize(
            features.joint_orientations
        ),
        joint_names=features.joint_names,
        frame_time=features.frame_time,
    )


def denormalize(features: MotionFeatures, stats: MotionStats) -> MotionFeatures:
    return MotionFeatures(
        root_linear_velocity=stats.root_linear_velocity.denormalize(
            features.root_linear_velocity
        ),
        root_angular_velocity=stats.root_angular_velocity.denormalize(
            features.root_angular_velocity[:, np.newaxis]
        )[:, 0],
        joint_positions=stats.joint_positions.denormalize(features.joint_positions),
        joint_velocities=stats.joint_velocities.denormalize(features.joint_velocities),
        joint_orientations=stats.joint_orientations.denormalize(
            features.joint_orientations
        ),
        joint_names=features.joint_names,
        frame_time=features.frame_time,
    )
