"""Check the official ORCA description with zero hardware I/O."""
import argparse
import json
import mujoco
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", help="Official ORCA scene_right.xml")
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(args.scene)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    mujoco.mj_step(model, data, nstep=100)
    assert np.isfinite(data.qpos).all()
    print(json.dumps(dict(joints=model.njnt, actuators=model.nu, sim_seconds=data.time,
                          names=[model.joint(i).name for i in range(model.njnt)])))


if __name__ == "__main__":
    main()
