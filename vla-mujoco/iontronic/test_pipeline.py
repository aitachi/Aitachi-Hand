"""Offline tests. No training, optimizer updates, network or device commands."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from .data import load_windows
from .train import Policy, objective, pressure_scale, run, sha256, tensors


EXAMPLES = Path(__file__).resolve().parent / "examples" / "generated"
ROWS = EXAMPLES / "synthetic_windows.jsonl"
CALIBRATION = EXAMPLES / "calibration.json"


def options(stage, out, **changes):
    values = dict(stage=stage, data=ROWS, calibration=CALIBRATION, init=None, out=out,
                  execute=False, allow_synthetic_training=False, width=16, epochs=1,
                  batch_size=8, seed=17, lr=.0003, device="cpu")
    return SimpleNamespace(**(values | changes))


class PipelineTest(unittest.TestCase):
    def test_splits_and_invalid_adc_mask(self):
        rows, kind, groups = load_windows(ROWS, CALIBRATION, require_actions=True)
        self.assertEqual(kind, "synthetic_example")
        self.assertEqual([len(rows[k][0]) for k in rows], [84, 21, 21])
        train_x, valid, *_ = rows["train"]
        self.assertTrue((~valid).any())
        self.assertFalse(train_x[~valid].any())
        self.assertFalse(set(groups["train"]) & set(groups["test"]))

    def test_rejects_cross_split_objects(self):
        data = [json.loads(line) for line in ROWS.read_text().splitlines()]
        next(row for row in data if row["split"] == "test")["object_id"] = data[0]["object_id"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "leak.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in data))
            with self.assertRaisesRegex(ValueError, "crosses splits"):
                load_windows(path, CALIBRATION)

    def test_rejects_unaligned_timestamp_and_missing_sft_label(self):
        first, *rest = ROWS.read_text().splitlines()
        row = json.loads(first)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            corrupt = dict(row, next_time_s=row["time_s"][-1])
            path.write_text("\n".join([json.dumps(corrupt), *rest]))
            with self.assertRaisesRegex(ValueError, "off cadence"):
                load_windows(path, CALIBRATION, require_actions=True)
            row.pop("action_delta_rad")
            path.write_text("\n".join([json.dumps(row), *rest]))
            with self.assertRaisesRegex(ValueError, "requires every action"):
                load_windows(path, CALIBRATION, require_actions=True)

    def test_full_sft_graph_without_optimizer_update(self):
        train = load_windows(ROWS, CALIBRATION, True)[0]["train"]
        ds = tensors(train, *pressure_scale(train))
        batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=8)))
        model = Policy(16)
        params = tuple(model.parameters())
        loss, aux, action = objective(model, batch, "sft", torch.Generator().manual_seed(4))
        grads = torch.autograd.grad(loss, params)
        self.assertTrue(all(p.requires_grad for p in params))
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in grads))
        self.assertGreater(aux.item(), 0)
        self.assertGreater(action.item(), 0)

    def test_checkpoint_handoff_dry_runs_and_provenance_gate(self):
        train, kind, groups = load_windows(ROWS, CALIBRATION)
        mean, deviation = pressure_scale(train["train"])
        with TemporaryDirectory() as directory:
            out = Path(directory) / "must_not_be_created"
            init = Path(directory) / "untrained_contract_fixture.pt"
            fixture = dict(stage="pretrain", width=16, data_kind=kind, training_executed=False,
                           calibration_sha256=sha256(CALIBRATION), groups=groups,
                           pressure_mean=mean.tolist(), pressure_deviation=deviation.tolist(),
                           state_dict=Policy(16).state_dict())
            torch.save(fixture, init)
            with patch("torch.optim.AdamW", side_effect=AssertionError("No optimizers in offline tests")):
                for stage, checkpoint in (("pretrain", None), ("sft", init)):
                    with contextlib.redirect_stdout(io.StringIO()) as output:
                        run(options(stage, out, init=checkpoint))
                    report = json.loads(output.getvalue())
                    self.assertFalse(report["training_executed"])
                    self.assertGreater(report["trainable_parameters"], 0)
                with self.assertRaisesRegex(ValueError, "Synthetic data is for dry runs"):
                    run(options("pretrain", out, execute=True))
                with self.assertRaisesRegex(ValueError, "requires a trained"):
                    run(options("sft", out, execute=True, init=init, allow_synthetic_training=True))
                fixture["groups"]["train"].append(groups["test"][0])
                torch.save(fixture, init)
                with self.assertRaisesRegex(ValueError, "held-out SFT group"):
                    run(options("sft", out, init=init))
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
