"""Tactile-conditioned imitation and categorical clipped PPO on measured one-decision returns."""
import csv
import json
import hashlib
import platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import mujoco
from .collect import COMMANDS, SPLITS

OUT = Path("results/tactile")
SEEDS = (17, 29, 43)


def csvfile(name, rows):
    with (OUT/name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def probabilities(x, w):
    logits = x @ w
    exp = np.exp(logits - logits.max(1, keepdims=True))
    return exp / exp.sum(1, keepdims=True)


def scores(row, instruction):
    drift, force, contact = [float(row[k]) for k in ("max_drift_mm", "peak_tip_N", "multi_fraction")]
    drop = int(row["dropped"])
    held = not drop and drift < 60
    success = held and (force <= 12 if instruction == 0 else contact >= .90)
    reward = float(success) - .6*drop - .003*min(100, drift)
    reward -= .02*max(0, force-12) if instruction == 0 else .2*(1-contact)
    return int(success), reward


def main():
    start = datetime.now(timezone.utc)
    obs = np.load(OUT/"observations.npz")
    # Spatial average pooling preserves marker position in the RGB image.
    rgb = obs["rgb"].reshape(-1,4,12,4,16,3).mean((2,4)).reshape(-1,48)/255.
    raw = np.column_stack((rgb, obs["qpos"], np.log1p(obs["contact_N"].reshape(-1,30))))
    keys = obs["seeds"]
    index = {int(s): i for i,s in enumerate(keys)}
    splits = {k: np.array([index[s] for s in ids]) for k,ids in SPLITS.items()}
    mu, sd = raw[splits["train"]].mean(0), raw[splits["train"]].std(0)
    normalized = np.clip((raw-mu)/np.maximum(sd,.01), -5, 5)
    physics = {(int(r["seed"]),int(r["action"])):r for r in csv.DictReader((OUT/"physics.csv").open())}
    assert len(physics) == len(keys)*3
    rewards = np.array([[[scores(physics[int(key),a],l)[1] for a in range(3)] for l in range(2)] for key in keys]).reshape(-1,3)
    train, valid, test = [np.ravel(np.column_stack((2*splits[k],2*splits[k]+1))) for k in ("train","validation","test")]
    logs, evaluations, batches = [], [], []
    for seed in SEEDS:
        projection = np.random.default_rng(seed).normal(0,.12,(raw.shape[1],32))
        def features(touch=True, vision=True, lang=True):
            z = normalized.copy()
            if not touch: z[:,65:] = 0.
            if not vision: z[:,:48] = 0.
            h = np.column_stack((np.ones(len(z)), np.tanh(z @ projection)))
            h = np.repeat(h,2,axis=0)
            sign = np.tile([-1,1],len(z)) if lang else np.zeros(len(h))
            return np.column_stack((h,h*sign[:,None]))
        for method in ("bc","ppo"):
            for touch in (False,True):
                x = features(touch)
                rng = np.random.default_rng(seed)
                w = np.zeros((x.shape[1],3))
                value = np.zeros(x.shape[1])
                name = method+("-touch" if touch else "-blind")
                for epoch in range(1,81):
                    ids = rng.choice(train, 96)
                    xt = x[ids]
                    old = probabilities(xt,w)
                    if method == "ppo":
                        act = np.array([rng.choice(3,p=v) for v in old])
                    else:
                        act = rewards[ids].argmax(1)
                    target = rewards[ids,act]
                    one = np.eye(3)[act]
                    pos = np.arange(len(act))
                    advantage = target - xt @ value
                    advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
                    for _ in range(4 if method == "ppo" else 1):
                        p = probabilities(xt,w)
                        ratio = p[pos,act] / old[pos,act]
                        active = ~(((advantage>0)&(ratio>1.2))|((advantage<0)&(ratio<.8)))
                        scale = active*ratio*advantage if method=="ppo" else np.ones(len(act))
                        w += .08 * xt.T @ ((one-p)*scale[:,None]) / len(act)
                        if method == "ppo":
                            value += .035 * xt.T @ (target-xt@value) / len(act)
                    p = probabilities(xt,w)
                    ratio = p[pos,act]/old[pos,act]
                    objective = -np.minimum(ratio*advantage,np.clip(ratio,.8,1.2)*advantage).mean()
                    loss = objective if method=="ppo" else -np.log(p[pos,act]).mean()
                    va = (x[valid]@w).argmax(1)
                    logs.append(dict(method=name,seed=seed,epoch=epoch,samples=len(act),
                                loss=loss,value_mse=np.mean((target-xt@value)**2) if method=="ppo" else "",
                                exact_kl=np.mean(np.sum(old*np.log(old/p),1)),entropy=-np.mean(np.sum(p*np.log(p),1)),
                                clip_fraction=np.mean(abs(ratio-1)>.2),sample_reward=target.mean(),
                                validation_reward=rewards[valid,va].mean()))
                    batches.append(np.stack([ids,act]))
                np.savez_compressed(OUT/f"{name}-{seed}.npz",policy=w,critic=value,projection=projection,mu=mu,sd=sd)
                for ablation in (("intact","mask_touch","mask_language","mask_rgb") if touch else ("intact",)):
                    xf = features(touch and ablation!="mask_touch",ablation!="mask_rgb",ablation!="mask_language")
                    actions=(xf[test]@w).argmax(1)
                    for idx,a in zip(test,actions):
                        key=int(keys[idx//2]); l=idx%2
                        row=physics[key,int(a)]
                        success,reward=scores(row,l)
                        evaluations.append(dict(method=name,train_seed=seed,ablation=ablation,instruction=COMMANDS[l],
                              success=success,reward=reward,**row))
    for idx in test:
        key=int(keys[idx//2]); l=idx%2
        for name,a in (("fixed-light",0),("fixed-mid",1),("fixed-firm",2),("oracle",rewards[idx].argmax())):
            row=physics[key,int(a)]
            success,reward=scores(row,l)
            evaluations.append(dict(method=name,train_seed=0,ablation="intact",instruction=COMMANDS[l],
                                    success=success,reward=reward,**row))
    csvfile("training.csv",logs)
    csvfile("evaluation.csv",evaluations)
    np.savez_compressed(OUT/"training-batches.npz",sample_action=np.array(batches))
    files=[*OUT.glob("*"),*Path("tactile").glob("*.py"),Path("orca_project/contact_eval.py")]
    meta=dict(start_utc=start.isoformat(),finish_utc=datetime.now(timezone.utc).isoformat(),
              mujoco=mujoco.__version__,numpy=np.__version__,python=platform.python_version(),
              splits={k:list(v) for k,v in SPLITS.items()},training_seeds=SEEDS,
              hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.is_file() and f.name!="manifest.json"})
    (OUT/"manifest.json").write_text(json.dumps(meta,indent=2))
if __name__=="__main__":
    main()
