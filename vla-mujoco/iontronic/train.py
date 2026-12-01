"""Offline pressure pretraining and full-parameter policy SFT."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import JOINTS, WINDOW, load_windows


class Policy(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.sensor = nn.Sequential(nn.Linear(10, width), nn.GELU(), nn.GRU(width, width, batch_first=True))
        self.fuse = nn.Sequential(nn.Linear(width + JOINTS + 2, width), nn.LayerNorm(width), nn.GELU())
        self.reconstruct = nn.Linear(width, 5)
        self.predict = nn.Linear(width, 5)
        self.action = nn.Linear(width, JOINTS)

    def forward(self, x, valid, qpos, intent):
        sequence, last = self.sensor(torch.cat((x, valid.to(x.dtype)), dim=-1))
        command = F.one_hot(intent, num_classes=2).to(x.dtype)
        state = self.fuse(torch.cat((last[0], qpos, command), dim=-1))
        return self.reconstruct(sequence), self.predict(state), self.action(state)


def masked_huber(prediction, target, valid):
    return (F.smooth_l1_loss(prediction, target, reduction="none") * valid).sum() / valid.sum().clamp_min(1)


def objective(model, batch, stage, rng):
    x, valid, target, next_valid, qpos, intent, actions = batch
    hidden = (torch.rand(valid.shape, generator=rng).to(valid.device) < 0.2) & valid
    flat = valid.flatten(1)
    first_visible = F.one_hot(flat.to(torch.int64).argmax(dim=1), flat.shape[1]).reshape_as(valid).bool()
    # Ensure a reconstruction target even for short sparse windows.
    hidden |= first_visible & ~hidden.flatten(1).any(dim=1)[:, None, None]
    inputs = valid & ~hidden
    reconstruction, prediction, _ = model(x.masked_fill(~inputs, 0), inputs, qpos, intent)
    reconstruction_loss = masked_huber(reconstruction, x, hidden)
    prediction_loss = masked_huber(prediction, target, next_valid)
    auxiliary = reconstruction_loss + prediction_loss
    if stage == "pretrain":
        return auxiliary, auxiliary, None
    _, _, action = model(x, valid, qpos, intent)
    action_loss = F.smooth_l1_loss(action, actions)
    return action_loss + 0.15 * auxiliary, auxiliary, action_loss


def pressure_scale(train):
    x, valid = train[:2]
    count = valid.sum(axis=(0, 1))
    if np.any(count == 0):
        raise ValueError("Training split must observe every calibrated channel")
    log = np.log1p(x)
    mean = log.sum(axis=(0, 1)) / count
    deviation = np.sqrt((((log - mean) * valid) ** 2).sum(axis=(0, 1)) / count)
    return mean.astype(np.float32), np.maximum(deviation, 0.05).astype(np.float32)


def tensors(data, mean, deviation):
    x, valid, y, next_valid, qpos, intent, action = data
    x = np.where(valid, (np.log1p(x) - mean) / deviation, 0)
    y = np.where(next_valid, (np.log1p(y) - mean) / deviation, 0)
    return TensorDataset(*map(torch.from_numpy, (x, valid, y, next_valid, qpos, intent.astype(np.int64), action)))


def sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def metrics(model, loader, stage, device, rng, optimizer=None):
    model.train(optimizer is not None)
    total = np.zeros(3)
    seen = 0
    for batch in loader:
        batch = [value.to(device) for value in batch]
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(optimizer is not None):
            loss, auxiliary, action = objective(model, batch, stage, rng)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite objective")
            if optimizer is not None:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
        n = len(batch[0])
        total += n * np.array([loss.item(), auxiliary.item(), 0 if action is None else action.item()])
        seen += n
    loss_value, aux_value, action_value = total / seen
    return {"loss": loss_value, "auxiliary": aux_value, "action": action_value if stage == "sft" else ""}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("pretrain", "sft"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--init", type=Path, help="Local checkpoint produced by the pretrain stage")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Default. CPU forward check only")
    mode.add_argument("--execute", action="store_true", help="Opt in to real optimizer updates")
    parser.add_argument("--allow-synthetic-training", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def run(args):
    if min(args.width, args.epochs, args.batch_size) <= 0 or not 0 < args.lr < 1:
        raise ValueError("Invalid training hyperparameters")
    if args.init and args.stage != "sft":
        raise ValueError("Pretraining starts from a fresh policy")
    if args.execute and (args.out is None or (args.stage == "sft" and args.init is None)):
        raise ValueError("Execution requires --out, and SFT execution also requires --init")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows, kind, groups = load_windows(args.data, args.calibration, args.stage == "sft")
    if args.execute and kind == "synthetic_example" and not args.allow_synthetic_training:
        raise ValueError("Synthetic data is for dry runs unless explicitly allowed")
    calibration_hash = sha256(args.calibration)
    mean, deviation = pressure_scale(rows["train"])
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu", weights_only=True)
        if (checkpoint["stage"], checkpoint["width"], checkpoint["calibration_sha256"]) != (
            "pretrain", args.width, calibration_hash
        ):
            raise ValueError("Incompatible pretraining checkpoint or calibration")
        if checkpoint["data_kind"] != kind:
            raise ValueError("Checkpoint and SFT data provenance differ")
        if args.execute and checkpoint["training_executed"] is not True:
            raise ValueError("SFT execution requires a trained pretraining checkpoint")
        previous = checkpoint["groups"]
        if set(previous["train"]).intersection(groups["validation"] + groups["test"]) or set(
            previous["validation"]
        ).intersection(groups["test"]):
            raise ValueError("Pretraining exposed a held-out SFT group")
        mean = np.asarray(checkpoint["pressure_mean"], dtype=np.float32)
        deviation = np.asarray(checkpoint["pressure_deviation"], dtype=np.float32)
        if mean.shape != (5,) or deviation.shape != (5,) or not np.isfinite(mean).all() or not (
            np.isfinite(deviation) & (deviation > 0)
        ).all():
            raise ValueError("Invalid checkpoint pressure normalizer")
    data = {split: tensors(split_rows, mean, deviation) for split, split_rows in rows.items()}
    device = torch.device(args.device if args.execute else "cpu")
    model = Policy(args.width).to(device)
    if args.init:
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    manifest = {
        "stage": args.stage, "data_kind": kind, "training_executed": args.execute,
        "data_sha256": sha256(args.data), "calibration_sha256": calibration_hash,
        "init_sha256": sha256(args.init) if args.init else None,
        "window_samples": WINDOW, "split_windows": {k: len(v) for k, v in data.items()},
        "groups": groups,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "seed": args.seed, "width": args.width, "device": str(device), "torch_version": str(torch.__version__),
    }
    if not args.execute:
        with torch.inference_mode():
            batch = next(iter(DataLoader(data["train"], batch_size=args.batch_size)))
            for value in objective(model, batch, args.stage, torch.Generator().manual_seed(args.seed)):
                if value is not None and not torch.isfinite(value):
                    raise FloatingPointError("Dry-run forward produced a non-finite output")
        visible = {key: value for key, value in manifest.items() if key != "groups"}
        print(json.dumps(visible, sort_keys=True))
        return

    args.out.mkdir(parents=True, exist_ok=False)
    manifest.update(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(data["train"], batch_size=args.batch_size, shuffle=True, generator=generator)
    validation = DataLoader(data["validation"], batch_size=args.batch_size)
    best = float("inf")
    with (args.out / "training.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("epoch", "train_loss", "validation_loss", "train_aux", "validation_aux", "train_action", "validation_action"))
        for epoch in range(1, args.epochs + 1):
            t = metrics(model, loader, args.stage, device, generator, optimizer)
            v = metrics(model, validation, args.stage, device, torch.Generator().manual_seed(args.seed + 1))
            writer.writerow([epoch, t["loss"], v["loss"], t["auxiliary"], v["auxiliary"], t["action"], v["action"]])
            handle.flush()
            if v["loss"] < best:
                best = v["loss"]
                saved = dict(manifest, best_epoch=epoch, validation_loss=best,
                             state_dict=model.state_dict(), pressure_mean=mean.tolist(), pressure_deviation=deviation.tolist())
                temp = args.out / "best.pt.tmp"
                torch.save(saved, temp)
                os.replace(temp, args.out / "best.pt")
    selected = torch.load(args.out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(selected["state_dict"])
    test = metrics(model, DataLoader(data["test"], batch_size=args.batch_size), args.stage, device,
                   torch.Generator().manual_seed(args.seed + 2))
    (args.out / "test.json").write_text(json.dumps(test, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run(arguments())
