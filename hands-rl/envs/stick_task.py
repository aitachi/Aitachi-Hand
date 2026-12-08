"""Task 4: ahand_stick — twirl a chopstick about its long axis.

The chopstick (160 mm x 6 mm square section) starts resting on the
index/middle pads under the thumb near the pinch point; the agent must
accumulate net roll about the stick's long axis (pen-twirl style) without
dropping it.
"""
from __future__ import annotations

import numpy as np

from .twirl_env import TwirlEnvBase


class AitachiStickEnv(TwirlEnvBase):
    scene_key = "stick"
    spin_axis_local = np.array([1.0, 0.0, 0.0])   # long axis
    object_offset = np.array([0.0, 0.0, 0.0])
    success_rad = np.pi
