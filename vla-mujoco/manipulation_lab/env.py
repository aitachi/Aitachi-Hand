"""Reduced MuJoCo fixtures. Control the tools, never the passive object."""
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class Task:
    name: str
    phases: tuple
    mechanism: str = "slide"


PROJECTS = {
    "hand": (
        Task("grasp", (0.08, 0.14)),
        Task("slip", (0.14, 0.14)),
        Task("knob", (0.10, -0.04), "hinge"),
    ),
    "bimanual": (
        Task("drawer", (0.16, -0.06)),
        Task("transfer", (0.05, 0.17)),
        Task("fold", (0.09, 0.20), "hinge"),
    ),
}

HORIZON = 100
ACTION_DIM = 2
SCALE = 0.25


def model_for(task):
    hinge = task.mechanism == "hinge"
    joint = '<joint name="object" type="hinge" axis="0 0 1" damping=".09"/>' if hinge else (
        '<joint name="object" type="slide" axis="1 0 0" damping="1.8"/>'
    )
    geom = ('<geom name="workpiece" type="box" pos="0 .13 0" size=".028 .075 .022" mass=".10"/>'
            if hinge else '<geom name="workpiece" type="box" size=".025 .21 .022" mass=".17"/>')
    y = .13 if hinge else 0
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco model="{task.name}">
      <option timestep=".003" gravity="0 0 0" integrator="implicitfast"/>
      <visual><global offwidth="64" offheight="64"/></visual>
      <worldbody>
        <geom type="plane" size=".6 .6 .1" pos="0 0 -.045" rgba=".12 .14 .17 1"
              contype="0" conaffinity="0"/>
        <camera name="overhead" pos="0 0 .68" quat="1 0 0 0"/>
        <body name="left" pos="0 {y-.025} 0">
          <joint name="left" type="slide" axis="1 0 0" range="-.29 .29" damping="4"/>
          <geom name="left_pad" type="sphere" size=".019" mass=".055" rgba=".1 .7 .9 1"/>
        </body>
        <body name="right" pos="0 {y+.025} 0">
          <joint name="right" type="slide" axis="1 0 0" range="-.29 .29" damping="4"/>
          <geom name="right_pad" type="sphere" size=".019" mass=".055" rgba=".9 .45 .12 1"/>
        </body>
        <body name="workpiece">{joint}{geom}</body>
      </worldbody>
      <actuator>
        <position joint="left" kp="36" ctrllimited="true" ctrlrange="-.29 .29"
                  forcelimited="true" forcerange="-5 5"/>
        <position joint="right" kp="36" ctrllimited="true" ctrlrange="-.29 .29"
                  forcelimited="true" forcerange="-5 5"/>
      </actuator>
    </mujoco>""")


class Fixture:
    def __init__(self, project):
        self.tasks = PROJECTS[project]
        self.models = [model_for(task) for task in self.tasks]

    def reset(self, seed, instruction=None, ood=False):
        self.rng = np.random.default_rng(seed)
        self.task_id = int(self.rng.integers(3))
        self.task = self.tasks[self.task_id]
        self.direction = int(self.rng.choice([-1, 1])) if instruction is None else int(instruction)
        self.model = self.models[self.task_id]
        self.data = mujoco.MjData(self.model)
        self.ood = ood
        self.phase = self.elapsed = self.hold = self.contacts = 0
        self.peak_depth = 0.
        self.perturbed = False
        self.start = float(self.rng.choice([-1, 1]) * self.rng.uniform(.034, .058)) if ood else float(self.rng.uniform(-.033, .033))
        self.data.qpos[:] = [-.22, .22, self.start]
        self.data.ctrl[:] = self.data.qpos[:2]
        self.model.dof_damping[2] = (.09 if self.task.mechanism == "hinge" else 1.8) * self.rng.uniform(.75, 1.25)
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    @property
    def goal(self):
        return self.start + self.direction * self.task.phases[self.phase]

    def observe(self):
        q = self.data.qpos
        # RGB markers on a calibrated 1D fixture schematic, plus motor proprioception.
        # The policy receives pixels rather than passive-object qpos.
        rgb = np.zeros((3, 64, 3), dtype=np.float32)
        def mark(row, value, channel):
            cell = np.clip((value / .60 + .5) * 63, 0, 62.999)
            lo = int(cell)
            rgb[row, lo, channel] = 1 - (cell - lo)
            rgb[row, lo + 1, channel] = cell - lo
        mark(0, q[2], 0)
        mark(1, self.start, 1)
        mark(2, q[2] + 0.015 * self.data.qvel[2], 2)
        language = np.zeros(6, dtype=np.float32)
        language[2 * self.task_id + int(self.direction > 0)] = 1
        state = np.array([*q[:2], *self.data.qvel[:2] * .1, self.phase], dtype=np.float32)
        return rgb, language, state

    def expert(self):
        q = self.data.qpos[2]
        goal = self.goal
        # Hinge coordinates are angles. Positive contact displacement produces
        # negative rotation because the contact lever projects along +Y.
        coefficient = -.13 if self.task.mechanism == "hinge" else 1.
        object_x, target_x = coefficient * q, coefficient * goal
        gap = .038 if self.task.mechanism == "hinge" else .040
        center = np.clip(target_x, object_x - .032, object_x + .032)
        command = [center - gap, center + gap]
        return np.clip(np.array(command) / SCALE, -1, 1)

    def step(self, action):
        u = np.asarray(action, dtype=float)
        if u.shape != (2,) or not np.isfinite(u).all():
            raise ValueError("expected two finite action coordinates")
        previous_error = abs(self.goal - self.data.qpos[2])
        desired = np.clip(u, -1, 1) * SCALE
        self.data.ctrl[:] += np.clip(desired - self.data.ctrl, -.037, .037)
        self.elapsed += 1
        if self.task.name == "slip" and self.phase == 1 and self.hold == 1 and not self.perturbed:
            self.data.qvel[2] += -.36 * self.direction
            self.hold = 0
            self.perturbed = True
        for _ in range(8):
            mujoco.mj_step(self.model, self.data)
            if self.data.ncon:
                self.contacts += 1
                self.peak_depth = max(self.peak_depth, max(0., -min(c.dist for c in self.data.contact)))
        error = abs(self.goal - self.data.qpos[2])
        tolerance = .050 if self.task.mechanism == "hinge" else .027
        stationary = abs(self.data.qvel[2]) < .26
        within = error < tolerance
        self.hold = self.hold + 1 if within and stationary else 0
        phase_done = self.hold >= 3
        success = phase_done and self.phase == 1
        if phase_done and self.phase == 0:
            self.phase = 1
            self.hold = 0
        reward = 9 * (previous_error - error) - .003 - .07 * error + float(phase_done) + 2 * float(success)
        return self.observe(), float(reward), success, self.elapsed >= HORIZON, {
            "success": success, "error": error, "contacts": self.contacts, "peak_depth_mm": self.peak_depth * 1000,
        }


def features(obs, without_language=False):
    rgb, language, state = obs
    xs = np.linspace(-.30, .30, 64)
    markers = np.einsum("rcj,c->rj", rgb, xs).diagonal()
    return np.concatenate([markers * 5, np.zeros_like(language) if without_language else language,
                           state * [5, 5, 1, 1, 1]]).astype(np.float32)
