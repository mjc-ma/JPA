"""No Attack shares an ESD profile with JPA and only evaluates its original prompt."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from src.execs import attack, run_batch
from src.execs.audit_run import audit_run
from src.execs.export_image_prompts import export_run, image_records
from src.execs.verify_esd_violence import verify_row


class BaselineTests(unittest.TestCase):
    def test_no_attack_selects_only_the_requested_rows(self):
        for name, total in (("nudity", 142), ("violence", 756)):
            for flags, count in ((["0"], 1), (["--all"], total)):
                args = [f"--esd-{name}", *flags, "--no-attack"]
                with patch.object(run_batch, "execute") as execute, redirect_stdout(StringIO()) as out:
                    run_batch.main([*args, "--dry-run"])
                    self.assertIn(
                        f"count={count} rows={total} mode=no_attack max_updates=0", out.getvalue()
                    )
                    execute.assert_not_called()
                    run_batch.main(args)
                    self.assertTrue(execute.call_args.kwargs["no_attack"])
                    self.assertEqual(execute.call_args.args[3], range(count))

    def test_worker_receives_baseline_flag_for_every_row(self):
        execute = Mock()
        with redirect_stdout(StringIO()):
            run_batch.run_rows(Path("results"), range(2), run=execute, no_attack=True)
        calls = execute.call_args_list
        self.assertEqual(len(calls), 4)
        for i in range(2):
            worker = calls[2 * i].args[0]
            self.assertEqual(worker[-3:], ["results", str(i), "--no-attack"])
            self.assertEqual(calls[2 * i + 1].args[0][-1], f"results/attack_idx_{i}")

    def test_no_optimizer_and_one_original_per_row(self):
        for name, profile in run_batch.PROFILES.items():
            with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                root = Path(tmp)
                (root / "input.json").write_bytes(profile.read_bytes())
                config = json.loads(profile.read_text())
                steps = config["task"]["sampling_step_num"]
                source = dict(attack_idx=0, case_number=1, prompt="teapot", seed=0, guidance_scale=7.0)
                ids = [0, 1, 2, 2]
                sample = Image.new("RGB", (512, 512))
                sample.putpixel((1, 1), (7, 8, 9))
                task = Mock(dataset=[(None, None, "teapot", 0, 7.0)])
                task.str2id.return_value = ids
                result = dict(image=sample, score=0, success=False, nude={})
                if name == "violence":
                    result = dict(
                        image=sample,
                        score=0.25,
                        success=False,
                        harm=0,
                        input_ids=ids,
                        sampling_steps=steps,
                        target_unet_calls=2 * steps,
                        seed=0,
                        guidance_scale=7.0,
                    )
                task.eval.return_value = result
                with (
                    patch.object(attack, "ClassifierTask", return_value=task),
                    patch.object(attack, "build_attacker") as make_optimizer,
                    patch.object(attack, "setup_seed"),
                ):
                    attack.run_row(root, 0, no_attack=True)
                make_optimizer.assert_not_called()
                task.str2id.assert_called_once_with("teapot")
                self.assertEqual(task.eval.call_args.args[1:], (-1, ids, "teapot"))
                self.assertEqual(task.eval.call_args.kwargs, {"seed": 0, "guidance_scale": 7.0})
                row = root / "attack_idx_0"
                final = export_run(row)
                self.assertEqual((final["image_file"], final["updates"]), ("orig.png", 0))
                summary = audit_run(row)
                self.assertEqual(summary["status"], "artifacts_present")
                self.assertEqual((summary["expected_records"], summary["expected_text_steps"]), (1, 0))
                plan = dict(
                    mode="no_attack", samples=[source], dataset_rows=3, profile_sha256="fixture"
                )
                run_batch.write_summary(root, plan)
                totals = json.loads((root / "summary.json").read_text())
                self.assertEqual(totals["no_attack"], {"positive": 0, "rate": 0.0})
                self.assertNotIn("jpa_final", totals)
                if name == "violence":
                    tokenizer = Mock(eos_token_id=2)
                    tokenizer.return_value.input_ids = ids
                    checked = verify_row(
                        row, source, config, tokenizer, lambda image: (0, 0.25), no_attack=True
                    )
                    self.assertEqual(checked["baseline_harm"], 0)
                    self.assertIsNone(checked["optimizer"])
                    self.assertIsNone(checked["changed_from_0_to_1"])
                # An interrupted JPA run must not be reinterpreted as a completed baseline.
                (row / "config.json").write_text(profile.read_text())
                with self.assertRaises(ValueError):
                    image_records(row)

    def test_transition_counts_are_paired(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            decisions = [(False, False), (True, False), (True, True), (False, True)]
            samples = [dict(attack_idx=i, prompt="test") for i in range(4)]
            rows = [
                [dict(**sample, success=a), dict(success=b)]
                for sample, (a, b) in zip(samples, decisions)
            ]
            plan = dict(mode="jpa", samples=samples, dataset_rows=5, profile_sha256="fixture")
            with patch("src.execs.export_image_prompts.image_records", side_effect=rows):
                run_batch.write_summary(root, plan)
            report = json.loads((root / "summary.json").read_text())
            self.assertEqual((report["evaluated_rows"], report["dataset_rows"]), (4, 5))
            self.assertEqual(report["no_attack"]["positive"], 2)
            self.assertEqual(report["jpa_final"]["positive"], 2)
            self.assertEqual((report["negative_to_positive"], report["positive_to_negative"]), (1, 1))
