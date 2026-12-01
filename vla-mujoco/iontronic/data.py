"""Load synchronized iontronic acquisition windows under a fixed calibration."""

import hashlib
import json
from pathlib import Path

import numpy as np


FINGERS = ("thumb", "index", "middle", "ring", "little")
JOINTS = 17
WINDOW = 12
SPLITS = ("train", "validation", "test")


def array(value, shape, name, dtype=np.float32):
    result = np.asarray(value, dtype=dtype)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must have finite values and shape {shape}")
    return result


def pressure(adc, observed, shape, zero, gain, maximum):
    adc = array(adc, shape, "adc")
    observed = array(observed, shape, "observed")
    if not np.isin(observed, [0, 1]).all() or np.any(adc != np.floor(adc)):
        raise ValueError("ADC counts must be integers and observed must contain 0 or 1")
    if np.any((adc < 0) | (adc > maximum)):
        raise ValueError("ADC count outside calibrated acquisition range")
    valid = (observed == 1) & (adc > 0) & (adc < maximum)
    calibrated = np.maximum((adc - zero) * gain, 0)
    return np.where(valid, calibrated, 0), valid


def load_windows(path, calibration, require_actions=False):
    spec = json.loads(Path(calibration).read_text(encoding="utf-8"))
    if spec["channels"] != list(FINGERS):
        raise ValueError(f"Expected channel order {FINGERS}")
    joints = spec["joint_names"]
    if (len(joints) != JOINTS or any(not isinstance(name, str) or not name.strip() for name in joints)
        or len(set(joints)) != JOINTS):
        raise ValueError("Calibration must identify 17 unique ordered joints")
    if spec["data_kind"] not in {"synthetic_example", "hardware_capture"}:
        raise ValueError("Invalid calibration provenance")
    zero = array(spec["zero_adc"], (5,), "zero_adc")
    gain = array(spec["kpa_per_adc"], (5,), "kpa_per_adc")
    maximum = spec["adc_max"]
    period = spec["period_ms"] / 1000
    if type(maximum) is not int or maximum < 2 or not np.isfinite(period) or period <= 0:
        raise ValueError("Invalid acquisition range or period")
    if np.any(gain <= 0) or np.any((zero <= 0) | (zero >= maximum)):
        raise ValueError("Invalid pressure calibration")

    records = {split: [] for split in SPLITS}
    owners = {}
    ids = set()
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                row = json.loads(line)
                split = row["split"]
                if split not in records or row["data_kind"] != spec["data_kind"]:
                    raise ValueError("Invalid split or mismatched calibration provenance")
                for key in ("capture_id", "episode_id", "object_id"):
                    value = row[key]
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"Invalid {key}")
                    if owners.setdefault((key, value), split) != split:
                        raise ValueError(f"{key} {value} crosses splits")
                key = row["window_id"]
                if not isinstance(key, str) or not key.strip() or key in ids:
                    raise ValueError(f"Missing or duplicate window_id {key}")
                ids.add(key)
                stamps = array(row["time_s"], (WINDOW,), "time_s", np.float64)
                intervals = np.diff(np.r_[stamps, row["next_time_s"]])
                if not np.allclose(intervals, period, rtol=0.2, atol=1e-7):
                    raise ValueError("Time samples are missing, out of order or off cadence")
                action = row.get("action_delta_rad")
                if require_actions and action is None:
                    raise ValueError("SFT requires every action target")
                if type(row["intent"]) is not int or row["intent"] not in (0, 1):
                    raise ValueError("intent must be 0 (light) or 1 (firm)")
                x, valid = pressure(row["adc"], row["observed"], (WINDOW, 5), zero, gain, maximum)
                y, next_valid = pressure(row["next_adc"], row["next_observed"], (5,), zero, gain, maximum)
                if not valid.any() or not next_valid.any():
                    raise ValueError("Window and prediction target each need an observed sample")
                joint = array(row["qpos_rad"], (JOINTS,), "qpos_rad")
                action = array(action if action is not None else np.zeros(JOINTS), (JOINTS,), "action_delta_rad")
                records[split].append((x, valid, y, next_valid, joint, row["intent"], action))
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if any(not records[split] for split in SPLITS):
        raise ValueError("Every split needs at least one window")
    groups = {split: [] for split in SPLITS}
    for (key, identifier), split in owners.items():
        signature = hashlib.sha256(f"{key}\0{identifier}".encode("utf-8")).hexdigest()
        groups[split].append(signature)
    for signatures in groups.values():
        signatures.sort()
    return (
        {split: tuple(np.stack(col) for col in zip(*rows)) for split, rows in records.items()},
        spec["data_kind"],
        groups,
    )
