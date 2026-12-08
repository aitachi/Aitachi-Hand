"""Task 3: ahand_coin — twirl a coin between the thumb and index fingertips.

The coin (22 mm diameter, 2.4 mm thick) starts lightly pinched with its
symmetry axis along the thumb->index pinch normal; the agent must accumulate
net rotation about that axis (finger-spun coin twirl) without dropping it.
"""
from __future__ import annotations

import numpy as np

from .twirl_env import TwirlEnvBase


class AitachiCoinEnv(TwirlEnvBase):
    scene_key = "coin"
    spin_axis_local = np.array([0.0, 0.0, 1.0])   # cylinder symmetry axis
    object_offset = np.zeros(3)
    success_rad = 2.0 * np.pi
    yaw_jitter: float = 0.5
