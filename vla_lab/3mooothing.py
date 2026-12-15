"""Least-squares smoothing of arm targets using a third-difference penalty."""

import numpy as np


#########################
# Smoothing matrices
#########################


def _solution_map(chunk_size: int, weight: float, history_size: int) -> np.ndarray:
    transform = np.eye(history_size + chunk_size)
    free = slice(history_size or 1, -1)
    jerk = np.sqrt(weight) * np.diff(transform, n=3, axis=0)
    fixed_jerk = -jerk.copy()
    fixed_jerk[:, free] = 0

    # Move the fixed targets' jerk contribution to the right-hand side.
    transform[free] = np.linalg.lstsq(
        np.vstack((transform[free, free], jerk[:, free])),
        np.vstack((transform[free], fixed_jerk)),
        rcond=None,
    )[0]
    return transform[history_size:]


#########################
# Chunk smoothing
#########################


class JerkSmoother:
    def __init__(self, chunk_size: int, weight: float):
        self._initial_map = _solution_map(chunk_size, weight, 0)
        continuation_map = _solution_map(chunk_size, weight, 3)
        self._history_map = continuation_map[:, :3]
        self._continuation_map = continuation_map[:, 3:]

    def smooth(self, targets: np.ndarray, history: list[np.ndarray]) -> np.ndarray:
        """Smooth a chunk, using the last three applied targets when available."""
        if len(history) < 3:
            return self._initial_map @ targets
        return self._continuation_map @ targets + self._history_map @ np.asarray(history[-3:])
