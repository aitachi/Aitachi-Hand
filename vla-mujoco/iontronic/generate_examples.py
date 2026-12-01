"""Render synthetic acquisition and example history from the archived design."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import FINGERS, JOINTS, SPLITS, WINDOW


SYNTHETIC = "synthetic_example"
TICKS = 40
PERIOD_MS = 20
ZERO = np.array([420, 405, 391, 407, 410])
GAIN = np.array([.035, .033, .037, .034, .036])
ADC_MAX = 4095


def csv_file(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def trace(scenario, rng):
    phase = np.clip((np.arange(TICKS) - 5) / 20, 0, 1)[:, None]
    end = np.asarray(scenario["end_kpa"], dtype=float)
    tick = scenario["slip_tick"]
    fraction = scenario["drop_fraction"]
    issue = scenario["sensor_issue"]
    if (end.shape != (5,) or not np.all((5 <= end) & (end <= 65)) or
        type(tick) is not int or not 12 <= tick <= 30 or not .05 <= fraction <= .55 or
        issue not in {"none", "dropout", "saturation", "drift"}):
        raise ValueError(f"Invalid synthetic scenario {scenario['id']}")
    reference = phase ** 1.3 * end + rng.normal(0, 0.3, (TICKS, 5))
    reference[tick:tick + 4, 1:3] *= 1 - fraction
    reference = np.maximum(reference, 0)
    counts = np.rint(reference / GAIN + ZERO + rng.normal(0, 3, reference.shape)).astype(int)
    observed = np.ones_like(counts)
    if issue == "dropout":
        counts[tick:tick + 3, 1] = 0
        observed[tick:tick + 3, 1] = 0
    elif issue == "saturation":
        counts[tick:tick + 3, 0] = ADC_MAX
    elif issue == "drift":
        counts[:, 3] += np.arange(TICKS) * 3
    stamps = np.round(np.arange(TICKS) * PERIOD_MS / 1000, 6)
    qpos = phase * np.linspace(.15, .70, JOINTS) + rng.normal(0, .004, (TICKS, JOINTS))
    intent = scenario["intent"]
    # Illustrative labels. Their units are radians per control decision.
    delta = (.010 + .005 * intent) * (1 - phase) * np.linspace(.1, 1, JOINTS)
    delta[tick:tick + 4, 2:7] += .004 * (1 if intent else -1)
    return counts.clip(0, ADC_MAX), observed, reference, stamps, qpos, delta


def generate(design_path, out):
    design = json.loads(design_path.read_text(encoding="utf-8"))
    provenance = design["provenance"]
    if (provenance["data_kind"] != SYNTHETIC or provenance["training_executed"] is not False or
        provenance["hardware_measurement"] is not False):
        raise ValueError("Expected an explicitly synthetic design")
    scenarios = design["scenarios"]
    if (len({s["id"] for s in scenarios}) != 6 or len(scenarios) != 6 or
        len({s["object_id"] for s in scenarios}) != 6 or
        [sum(s["split"] == k for s in scenarios) for k in SPLITS] != [4, 1, 1]):
        raise ValueError("Expected six unique objects and a 4/1/1 split")
    out.mkdir(parents=True, exist_ok=True)
    calibration = dict(data_kind=SYNTHETIC, channels=FINGERS,
                       joint_names=[f"synthetic_axis_{j + 1:02d}" for j in range(JOINTS)],
                       zero_adc=ZERO.tolist(),
                       kpa_per_adc=GAIN.tolist(), adc_max=ADC_MAX, period_ms=PERIOD_MS)
    (out / "calibration.json").write_text(
        json.dumps(calibration, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    rng = np.random.default_rng(17029)
    samples, windows = [], []
    for scenario in scenarios:
        for replicate in range(3):
            adc, observed, reference, time, qpos, delta = trace(scenario, rng)
            capture = f"{scenario['id']}-{replicate}"
            metadata = dict(data_kind=SYNTHETIC, capture_id=capture, episode_id=capture,
                            object_id=scenario["object_id"], split=scenario["split"], intent=scenario["intent"])
            for i in range(TICKS):
                sample = dict(metadata, time_s=time[i], sample_index=i, sensor_issue=scenario["sensor_issue"])
                for j, finger in enumerate(FINGERS):
                    sample.update({f"{finger}_adc": adc[i, j], f"{finger}_observed": observed[i, j],
                                   f"{finger}_reference_kpa": round(reference[i, j], 4)})
                samples.append(sample)
            for i in range(WINDOW, TICKS, 4):
                start = i - WINDOW
                windows.append(dict(metadata, window_id=f"{capture}-{i}", time_s=time[start:i].tolist(),
                                    adc=adc[start:i].tolist(), observed=observed[start:i].tolist(),
                                    next_time_s=float(time[i]), next_adc=adc[i].tolist(), next_observed=observed[i].tolist(),
                                    qpos_rad=qpos[i - 1].round(6).tolist(), action_delta_rad=delta[i - 1].round(6).tolist()))
    csv_file(out / "synthetic_pressure_acquisition.csv", samples)
    with (out / "synthetic_windows.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for window in windows:
            handle.write(json.dumps(window, separators=(",", ":")) + "\n")
    history = design["history"]
    if len(history) != 12 or {r["stage"] for r in history} != {"pretrain", "sft"}:
        raise ValueError("Invalid example history")
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    plotted_rows = []
    for axis, stage in zip(axes, ("pretrain", "sft")):
        rows = sorted((r for r in history if r["stage"] == stage), key=lambda r: r["step"])
        steps = [r["step"] for r in rows]
        if steps != list(range(100, 601, 100)):
            raise ValueError(f"Invalid example steps for {stage}")
        for key, label in (("train_loss", "Illustrative train"), ("validation_loss", "Illustrative validation")):
            values = [r[key] for r in rows]
            if not np.all(np.isfinite(values) & (np.array(values) > 0)):
                raise ValueError("Illustrative losses must be finite and positive")
            axis.plot(steps, values, marker="o", label=label)
        axis.set(title=stage.upper(), xlabel="Example step", ylabel="Illustrative objective")
        axis.legend(fontsize=8)
        axis.grid(alpha=.2)
        plotted_rows.extend(dict(data_kind=SYNTHETIC, training_executed=False, **r) for r in rows)
    figure.suptitle("Synthetic example - no training executed", fontweight="bold")
    figure.savefig(out / "synthetic_loss.png", dpi=170)
    plt.close(figure)
    csv_file(out / "synthetic_training_log.csv", plotted_rows)
    print(f"Generated {len(samples)} synthetic sample rows and {len(windows)} windows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate(args.design, args.out)
