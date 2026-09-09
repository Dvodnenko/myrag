from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np


class FeatureScaler:

    def __init__(self, feature_order: Sequence[str]):
        if len(feature_order) == 0:
            raise ValueError("feature_order must be non-empty")
        self.feature_order = list(feature_order)
        self.mean_: dict[str, float] | None = None
        self.std_: dict[str, float] | None = None

    @property
    def dim(self) -> int:
        return len(self.feature_order)

    def fit(self, raw_songs: Sequence[dict]) -> "FeatureScaler":
        """
        raw_songs: list of dicts, each containing at least the keys in
        feature_order, with raw (unscaled) numeric values.
        """
        if len(raw_songs) < 2:
            raise ValueError(
                "Need at least 2 songs to compute a meaningful std. "
                "Sample more of your catalog before fitting."
            )

        matrix = np.array(
            [[float(song[feat]) for feat in self.feature_order] for song in raw_songs]
        )

        means = matrix.mean(axis=0)
        stds = matrix.std(axis=0)

        # Guard against a constant feature (std=0) which would divide by zero.
        # If this happens, that feature carries no information anyway on
        # this catalog -- freeze it to std=1 so it just becomes 0 after
        # scaling instead of NaN.
        safe_stds = np.where(stds < 1e-8, 1.0, stds)

        self.mean_ = {feat: float(m) for feat, m in zip(self.feature_order, means)}
        self.std_ = {feat: float(s) for feat, s in zip(self.feature_order, safe_stds)}
        return self

    def _check_fitted(self):
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError(
                "FeatureScaler is not fitted yet. Call .fit(...) or .load(...) first."
            )

    def transform_raw(self, song: dict) -> np.ndarray:
        """
        Step A only: per-feature z-score scaling. Returns a raw (not yet
        unit-normalized) numpy vector. Exposed mainly for debugging/inspection.
        """
        self._check_fitted()
        values = np.array(
            [
                (float(song[feat]) - self.mean_[feat]) / self.std_[feat]
                for feat in self.feature_order
            ]
        )
        return values

    def transform(self, song: dict) -> np.ndarray:
        """
        Full pipeline: Step A (z-score) + Step B (unit normalize).
        This is what you should store in Milvus / use as a song vector.
        """
        scaled = self.transform_raw(song)
        norm = np.linalg.norm(scaled)
        if norm < 1e-12:
            # Degenerate case: every scaled feature is ~0 (e.g. a song that's
            # exactly average on every dimension). Avoid divide-by-zero;
            # return the zero vector as-is.
            return scaled
        return scaled / norm

    def save(self, path: str | Path) -> None:
        self._check_fitted()
        payload = {
            "feature_order": self.feature_order,
            "mean": self.mean_,
            "std": self.std_,
        }
        Path(path).write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "FeatureScaler":
        payload = json.loads(Path(path).read_text())
        scaler = cls(feature_order=payload["feature_order"])
        scaler.mean_ = payload["mean"]
        scaler.std_ = payload["std"]
        return scaler


def unit_normalize(vec: np.ndarray) -> np.ndarray:
    """
    Standalone helper for normalizing a vector that's already on comparable
    scale -- e.g. your user preference vector theta, which lives in the same
    (already-scaled) feature space as song vectors, so it only needs Step B.
    """
    vec = np.asarray(vec, dtype=float)
    norm = np.linalg.norm(vec)
    if norm < 1e-12:
        return vec
    return vec / norm
