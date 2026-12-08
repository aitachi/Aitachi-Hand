"""Render deterministic rollout videos of trained object-twirl policies.

Usage:
  MUJOCO_GL=egl python scripts/render_episodes.py --task stick \
      --run results_objects/stick_trpo_s3 --out videos/stick_trpo_s3.mp4 \
      [--episodes 8] [--baseline]

Picks the best episode (max |spin_deg|) among the evaluated seeds and writes
a slow-mo (x2) h264 mp4 via an ffmpeg rawvideo pipe.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs import TASKS  # noqa: E402

EVAL_SEEDS = [7001 + i for i in range(25)]
W, H, FPS = 1280, 720, 25


def run_episode(env, model, seed):
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        action = np.zeros(env.action_space.shape) if model is None \
            else model.predict(obs, deterministic=True)[0]
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return abs(info.get("spin_deg") or 0.0), info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=list(TASKS), required=True)
    parser.add_argument("--run", required=True, help="run dir with final_model.zip")
    parser.add_argument("--out", required=True)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--baseline", action="store_true", help="zero-action baseline")
    parser.add_argument("--full", action="store_true",
                        help="disable early success termination (full-length video)")
    args = parser.parse_args()

    import gymnasium as gym
    env = gym.make(TASKS[args.task])
    if args.full:
        env.unwrapped.success_rad = 1e9
    core = env.unwrapped.core
    model = None
    if not args.baseline:
        from stable_baselines3 import SAC, TD3, PPO
        zip_path = Path(args.run) / "final_model.zip"
        for cls in (SAC, TD3, PPO):
            try:
                model = cls.load(str(zip_path), device="cpu", print_system_info=False)
                break
            except Exception:
                continue
        assert model is not None, f"cannot load {zip_path}"

    # pre-score episodes deterministically (no rendering) to find the best one
    scores = []
    for seed in EVAL_SEEDS[:args.episodes]:
        spin, _ = run_episode(env, model, seed)
        scores.append(spin)
    best_i = int(np.argmax(scores))
    best_seed = EVAL_SEEDS[best_i]
    print(f"best episode: seed {best_seed} spin {scores[best_i]:.1f} deg "
          f"(of {args.episodes})", flush=True)

    core.model.vis.global_.offwidth = W
    core.model.vis.global_.offheight = H
    renderer = mujoco.Renderer(core.model, height=H, width=W)
    cam = mujoco.MjvCamera()
    palm = core.palm_position()
    cam.lookat[:] = [palm[0] - 0.05, palm[1], palm[2] + 0.02]
    cam.distance = 0.34
    cam.elevation = -18
    cam.azimuth = 128

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "medium", "-crf", "20",
         "-pix_fmt", "yuv420p", str(args.out)],
        stdin=subprocess.PIPE)

    obs, info = env.reset(seed=best_seed)
    frames = 0
    done = False
    while not done:
        action = np.zeros(env.action_space.shape) if args.baseline or model is None \
            else model.predict(obs, deterministic=True)[0]
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        for _ in range(2):  # x2 slow motion
            renderer.update_scene(core.data, camera=cam)
            ff.stdin.write(renderer.render().tobytes())
            frames += 1
    ff.stdin.close()
    ff.wait()
    renderer.close()
    env.close()
    print(f"wrote {args.out} frames={frames} spin={info.get('spin_deg'):.1f}deg "
          f"success={info.get('is_success')}", flush=True)


if __name__ == "__main__":
    main()
