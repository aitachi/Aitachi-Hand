"""Task 5: ahand_cap — flip a bottle cap 180 degrees with the fingers.

The cap (28 mm diameter, 12 mm tall) lies flat on the palm-up hand near the
finger bases; the four fingers flick its rim so it accumulates a net half
turn about a horizontal axis (open face <-> closed face flip), as in the
reference demonstration video. Success = |net flip| >= pi without dropping.
"""
from __future__ import annotations

import numpy as np

from .twirl_env import TwirlEnvBase


class AitachiCapEnv(TwirlEnvBase):
    scene_key = "cap"
    spin_axis_local = np.array([1.0, 0.0, 0.0])   # horizontal flip axis at reset
    object_offset = np.zeros(3)
    success_rad = np.pi
    yaw_jitter: float = 0.4
