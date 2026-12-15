"""Two synchronized MuJoCo views. The right panel hides finger geometry only at render time."""

import sys
import mujoco
from PIL import Image, ImageDraw, ImageFont
from envs.coin_v2 import AitachiCoinV2, controller


def render(seed=10000, high=False):
    if high:
        import os

        os.environ["GRIP_FAST"] = "1"
        from grip_train import Grip, policy
        from high_grip import action

        grip = Grip(horizon=150)
        env = grip.env
        grip.reset(seed=seed)
        grip.set_cycle(policy("cem", 11)(grip.obs()))
        act = lambda e: action(e, grip.cycle)
    else:
        env = AitachiCoinV2()
        act = controller
    env.reset(seed=seed)
    core = env.core
    cam = mujoco.MjvCamera()
    centre = core.object_position()
    frames = []

    def font(n):
        try:
            return ImageFont.truetype("DejaVuSans.ttf", n)
        except OSError:
            return ImageFont.load_default()

    with mujoco.Renderer(core.model, height=324, width=384) as renderer:
        for step in range(151):
            if step:
                _, _, done, truncated, info = env.step(act(env))
            else:
                done = truncated = False
            if step % 2 and not (done or truncated):
                continue
            panel = Image.new("RGB", (780, 424), "#112437")
            for j, (dist, az, el) in enumerate([(0.33, 112, -53), (0.099, 90, -88)]):
                cam.lookat[:] = centre
                cam.distance = dist
                cam.azimuth = az
                cam.elevation = el
                renderer.update_scene(core.data, camera=cam)
                if j:
                    for g in renderer.scene.geoms:
                        if (
                            g.objtype == mujoco.mjtObj.mjOBJ_GEOM
                            and g.objid != env.coin
                            and g.objid not in env.palm
                        ):
                            g.rgba[3] = 0.0
                panel.paste(Image.fromarray(renderer.render()), (4 + 392 * j, 44))
            pen = ImageDraw.Draw(panel)
            pen.text(
                (16, 11),
                "CEM  /  FRICTION 1.20  /  3 s" if high else "ORCA   /   PALM ROLL",
                font=font(18),
                fill="white",
            )
            pen.text(
                (404, 11), "CUTAWAY   /   FINGERS HIDDEN", font=font(16), fill="#8CDED3"
            )
            deg = -env.spin_acc * 180 / 3.141592653589793
            pen.text(
                (16, 382),
                f"{step * 0.02:4.2f} s     {deg:5.1f}° / 360°",
                font=font(18),
                fill="white",
            )
            pen.rectangle((286, 392, 611, 399), fill="#294968")
            pen.rectangle(
                (286, 392, 286 + 325 * max(0, min(1, deg / 360)), 399), fill="#59CFBF"
            )
            pen.text(
                (637, 382),
                "STABLE"
                if env.still >= 5
                else "BRAKE"
                if env.brake_at is not None
                else "ROLL",
                font=font(18),
                fill="#FFD67C",
            )
            frames.append(panel)
            if len(frames) == 1:
                panel.save("preview.png")
            if done or truncated:
                break
    print(seed, info)
    assert info["is_success"]
    frames[0].save(
        "coin_grip.gif" if high else "coin_v2.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[80] * (len(frames) - 1) + [900],
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    if "--high" in sys.argv:
        render(30000, high=True)
    else:
        render(int(sys.argv[1]) if len(sys.argv) > 1 else 10000)
