"""Historical V1 palm experiment, retained for cross-version evaluation."""
from __future__ import annotations

import numpy as np

from .twirl_env import TwirlEnvBase


class AitachiCoinEnv(TwirlEnvBase):
    scene_key = "coin"
    spin_axis_local = np.array([0.0, 0.0, 1.0])   # cylinder symmetry axis
    object_offset = np.zeros(3)
    success_rad = 2.0 * np.pi
    yaw_jitter: float = 0.5
