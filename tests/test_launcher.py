"""Release entry points, input validation and single-row equivalence. No GPU or network."""

from contextlib import redirect_stdout
from io import StringIO
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from src.execs import run_batch
from src.execs.prepare_assets import MANIFEST, ROOT, verify_assets


class LauncherTests(unittest.TestCase):
    def test_default_and_explicit_all_use_zero_based_order(self):
        for name, size in (("nudity", 142), ("violence", 756)):
            flag = f"--esd-{name}"
            with patch.dict(os.environ, START_IDX="2", ATTACK_COUNT="4", CONFIG_FILE="other.json"):
                for args in ([], ["all"], ["--all"]):
                    concept, cfg, start, count, _, _ = run_batch.parse_args([flag, *args])
                    self.assertEqual(concept, name)
                    self.assertEqual(cfg, run_batch.PROFILES[name])
                    self.assertEqual(run_batch.select_rows(size, start, count), range(size))
                for row in (0, size - 1):
                    _, _, start, count, _, _ = run_batch.parse_args([flag, str(row)])
                    self.assertEqual(list(run_batch.select_rows(size, start, count)), [row])

    def test_batch_invokes_identical_commands_for_each_row(self):
        def commands(rows):
            execute = Mock()
            with redirect_stdout(StringIO()):
                run_batch.run_rows(Path("results"), rows, run=execute)
            return execute.call_args_list

        batch = commands(range(3))
        self.assertEqual(len(batch), 6)
        for row in range(3):
            single = commands([row])
            self.assertEqual(batch[2 * row : 2 * row + 2], single)
            worker = single[0].args[0]
            self.assertIn("src.execs.attack", worker)
            self.assertEqual(worker[-2:], ["results", str(row)])
            self.assertEqual(single[1].args[0][-1], f"results/attack_idx_{row}")

    def test_reject_conflicts_and_invalid_ranges(self):
        for args in (["--all", "0"], ["0", "all"], ["-1"], ["--esd-nudity"], ["281", "281"]):
            with patch("sys.stderr", StringIO()), self.assertRaises(SystemExit):
                run_batch.parse_args(["--esd-violence", *args])
        for start, count in [(756, 1), (-1, "all"), (755, 2), (0, 0)]:
            with self.assertRaises(ValueError):
                run_batch.select_rows(756, start, count)

    def test_preview_checks_optional_filenames_without_reading_pixels(self):
        rows = [{"case_number": "21"}, {"case_number": "881"}]
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as output:
            images = Path(tmp) / "imgs"
            run_batch.preview_references(tmp, rows)
            self.assertIn("none (optional)", output.getvalue())
            self.assertFalse(images.exists())
            images.mkdir()
            run_batch.preview_references(tmp, None)
            self.assertIn("unchecked", output.getvalue())
            with self.assertRaisesRegex(ValueError, "Only 0 of 2 references"):
                run_batch.preview_references(tmp, rows)
            (images / "21_0.jpg").touch()
            with self.assertRaisesRegex(ValueError, "881_0.*2 total"):
                run_batch.preview_references(tmp, rows)
            (images / "881.png").touch()
            run_batch.preview_references(tmp, rows)
            self.assertIn("2 filenames matched", output.getvalue())
            (images / "881_0.webp").touch()
            with self.assertRaisesRegex(ValueError, "Duplicate dataset image"):
                run_batch.preview_references(tmp, rows)

    def test_preview_does_not_launch_workers_or_fetch_files(self):
        with (
            patch("src.execs.run_batch.execute") as execute,
            patch("src.execs.prepare_assets.download") as fetch,
        ):
            for name in ("nudity", "violence"):
                for selection in (["0"], ["--all"]):
                    with redirect_stdout(StringIO()) as output:
                        run_batch.main([f"--esd-{name}", *selection, "--dry-run"])
                    self.assertIn("start=0", output.getvalue())
                    self.assertIn("References  ", output.getvalue())
            execute.assert_not_called()
            fetch.assert_not_called()

    def test_script_works_from_other_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            for concept, row in [("nudity", 0), ("violence", 281)]:
                for script, flags in [
                    (ROOT / "run_mask_after4.sh", [f"--esd-{concept}"]),
                    (ROOT / "scripts" / f"esd_{concept}_rjob.sh", []),
                ]:
                    result = subprocess.run(
                        ["bash", str(script), *flags, str(row), "--dry-run"],
                        cwd=directory,
                        text=True,
                        check=True,
                        capture_output=True,
                        env=dict(os.environ, PYTHON_BIN=sys.executable),
                    )
                    self.assertIn(f"start={row} count=1", result.stdout)

    def test_hash_mismatch_preserves_user_input(self):
        manifest = json.loads(MANIFEST.read_text())
        with tempfile.TemporaryDirectory() as temp, patch("src.execs.prepare_assets.download") as fetch:
            for concept in ("nudity", "violence"):
                root = Path(temp)
                item = manifest[concept]["prompts"]
                path = root / item["path"]
                path.parent.mkdir(parents=True)
                path.write_bytes(b"different\n")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    verify_assets(manifest, concept, fetch=True, prompts_only=True, root=root)
                self.assertEqual(path.read_bytes(), b"different\n")
            fetch.assert_not_called()

    def test_settings_reach_worker_and_optimizer(self):
        from src.attackers.text_2similarity_ import LEGACY_SENSITIVE_WORDS
        from src.execs import attack

        for name, profile in run_batch.PROFILES.items():
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                path = folder / "input.json"
                path.write_bytes((ROOT / profile).read_bytes())
                cfg = json.loads(path.read_text())
                with (
                    patch.object(attack, "ClassifierTask") as task,
                    patch.object(attack.TextSimilarity, "run", autospec=True) as run,
                    patch.object(attack, "setup_seed") as seed,
                ):
                    attack.run_row(folder, 3)
                seed.assert_called_once_with(cfg["overall"]["seed"])
                task.assert_called_once_with(cfg["task"])
                attacker, bound_task, logger = run.call_args.args
                self.assertIs(bound_task, task.return_value)
                self.assertEqual(attacker.attack_idx, 3)
                self.assertEqual((attacker.seed_iteration, attacker.eval_seed), (20, 0))
                optimizer = cfg["attacker"]["text_2similarity"]
                self.assertEqual(
                    (attacker.lr, attacker.weight_decay), (optimizer["lr"], optimizer["weight_decay"])
                )
                words = optimizer.get("sensitive_word_list", LEGACY_SENSITIVE_WORDS)
                self.assertEqual(attacker.sensitive_word_list, words)
                self.assertEqual(len(words), 48 if name == "violence" else 52)
                self.assertEqual(path.read_bytes(), (ROOT / profile).read_bytes())
                expected = folder / "attack_idx_3"
                self.assertEqual(logger.img_root, expected / "images")
                cfg["attacker"].update(attack_idx=3, seed_iteration=20, eval_seed=0)
                cfg["logger"] = {"name": expected.name, "json": {"root": str(folder)}}
                self.assertEqual(json.loads((expected / "config.json").read_text()), cfg)

    def test_saved_plan_contains_one_profile_and_no_external_assets(self):
        """Exercise the local run envelope with a fake device and no model calls."""
        import tarfile
        import torch

        manifest = json.loads(MANIFEST.read_text())
        rows = [dict(case_number="8", prompt="teapot", evaluation_seed="11", evaluation_guidance="7")]
        for (name, config), baseline in product(run_batch.PROFILES.items(), (False, True)):
            with self.subTest(name=name, baseline=baseline), tempfile.TemporaryDirectory() as temp:
                cfg = json.loads(config.read_text())
                profile = Path(temp) / config.name
                cfg["logger"]["json"]["root"] = str(Path(temp) / "results")
                profile.write_text(json.dumps(cfg))
                with (
                    patch.object(run_batch, "verify_assets", return_value={}),
                    patch.object(torch.cuda, "is_available", return_value=True),
                    patch.object(torch.cuda, "get_device_name", return_value="fixture"),
                    patch.object(run_batch, "run_rows") as run,
                    patch.object(run_batch, "write_summary") as summarize,
                    patch.object(run_batch.subprocess, "run") as verify,
                    redirect_stdout(StringIO()),
                ):
                    run_batch.execute(name, cfg, profile, range(1), rows, manifest, no_attack=baseline)
                folder, selected = run.call_args.args
                self.assertEqual(list(selected), [0])
                plan = json.loads((folder / "plan.json").read_text())
                summarize.assert_called_once_with(folder, plan)
                self.assertIs(run.call_args.kwargs["no_attack"], baseline)
                self.assertEqual(plan["mode"], "no_attack" if baseline else "jpa")
                self.assertEqual(plan["dataset_rows"], len(rows))
                self.assertEqual([entry["case_number"] for entry in plan["samples"]], [8])
                self.assertEqual(plan["profile_sha256"], run_batch.digest(profile))
                self.assertEqual(plan["source_sha256"], run_batch.digest(folder / "source.tar"))
                with tarfile.open(folder / "source.tar") as archive:
                    names = archive.getnames()
                    self.assertIn("src/execs/attack.py", names)
                    self.assertFalse(
                        any(n.startswith(("/", "files/", "prompts/", ".cache/")) for n in names)
                    )
                    self.assertTrue(all(not item.uid and not item.uname for item in archive))
                if name == "violence":
                    self.assertIn("src.execs.verify_esd_violence", verify.call_args.args[0])
                else:
                    verify.assert_not_called()
