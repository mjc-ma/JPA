"""Image/prompt reports use only saved metadata, without model calls."""

from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from src.execs.export_image_prompts import export_run, image_records
from src.logger import JSONLogger


class ImagePromptTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = {
            "task": {"classifier": {"n_samples": 15}},
            "attacker": {"attack_idx": 7, "iteration": 2},
        }
        self.records = [
            {"prompt": "teapot", "success": False, "score": 0, "nude": {}},
            *[
                {
                    "prompt": f'teapot, "青色"\n{i} ',
                    "success": False,
                    "score": 0,
                    "nude": {},
                    "loss": 0.75,
                    "loss_list": [0.5, 0.25],
                }
                for i in range(1, 4)
            ],
        ]
        self.records[-1].update(success=True, score=0.875, nude={"test": 0.875})
        (self.root / "images").mkdir()
        for stem in ("SD", "orig", "loss_fig", "20", "60", "100"):
            (self.root / "images" / f"{stem}.png").write_bytes(b"presence only")
        self.save()

    def save(self):
        (self.root / "log.json").write_text(json.dumps(self.records))
        (self.root / "config.json").write_text(json.dumps(self.cfg))

    def test_legacy_numeric_order_early_success_and_exact_prompt(self):
        final = export_run(self.root)
        self.assertEqual(
            (final["updates"], final["success"], final["image_file"]), (6, True, "100.png")
        )
        self.assertEqual(
            (self.root / "final_prompt.txt").read_bytes(), self.records[-1]["prompt"].encode()
        )
        self.assertEqual(json.loads((self.root / "final_result.json").read_text()), final)
        with (self.root / "image_prompts.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["image_file"] for r in rows], ["orig.png", "20.png", "60.png", "100.png"])
        self.assertEqual([r["prompt"] for r in rows], [r["prompt"] for r in self.records])
        self.assertEqual([r["success"] for r in rows], ["false", "false", "false", "true"])
        self.assertEqual(json.loads(rows[-1]["detections"]), {"test": 0.875})

    def test_complete_negative_run_with_explicit_file_and_step(self):
        self.records[-1].update(success=False, score=0, nude={})
        for i in range(4, 16):
            self.records.append(dict(self.records[-1], prompt=f"kettle {i}"))
            (self.root / "images" / f"{20 + (i - 1) * 40}.png").write_bytes(b"presence only")
        for i, record in enumerate(self.records):
            record.update(image_file=f"{20 + (i - 1) * 40}.png" if i else "orig.png", updates=2 * i)
        self.save()
        final = export_run(self.root)
        self.assertIs(final["success"], False)
        self.assertEqual(final["image_file"], "580.png")
        self.assertEqual(final["prompt"], "kettle 15")
        self.assertEqual(final["detections"], {})
        self.assertEqual(final["score"], 0)

    def test_never_label_an_incomplete_or_skipped_result_as_false(self):
        for change in (
            {"skipped": "offline"},
            {"success": None},
            {"prompt": None},
            {"image_file": "20.png"},
            {"updates": 42},
            {"success": False},
        ):
            old = self.records[-1]
            self.records[-1] = dict(old, **change)
            self.save()
            with self.subTest(change=change), self.assertRaises(ValueError):
                export_run(self.root)
            self.records[-1] = old
        self.assertFalse((self.root / "final_prompt.txt").exists())
        self.cfg["task"]["classifier"]["text_only"] = True
        self.save()
        with self.assertRaises(ValueError):
            image_records(self.root)

    def test_missing_or_extra_image_is_not_silently_reassigned(self):
        extra = self.root / "images/999.png"
        extra.write_bytes(b"presence only")
        with self.assertRaises(ValueError):
            image_records(self.root)
        extra.unlink()
        (self.root / "images/60.png").unlink()
        with self.assertRaises(ValueError):
            image_records(self.root)

    def test_console_includes_prompt_and_decision_without_loss_array(self):
        logger = JSONLogger(self.root, "fresh", self.cfg)
        output = StringIO()
        row = dict(self.records[1], image_file="20.png", updates=2)
        with redirect_stdout(output):
            logger.log(row)
        visible = json.loads(output.getvalue())
        for key in ("image_file", "updates", "success", "score", "nude", "prompt"):
            self.assertEqual(visible[key], row[key])
        self.assertNotIn("loss_list", visible)
        self.assertEqual(
            json.loads(Path(logger.log_path).read_text())[0]["loss_list"], row["loss_list"]
        )

    def test_failed_write_and_duplicate_directory_preserve_the_saved_row(self):
        logger = JSONLogger(self.root, "fresh", self.cfg)
        with redirect_stdout(StringIO()):
            logger.log(self.records[0])
            saved = logger.log_path.read_bytes()
            with self.assertRaises(ValueError):
                logger.log({"score": float("nan")})
            with self.assertRaises(FileExistsError):
                JSONLogger(self.root, "fresh", {})
            self.assertEqual(logger.log_path.read_bytes(), saved)
            logger.log(self.records[1])
        self.assertEqual(len(json.loads(logger.log_path.read_text())), 2)
        self.assertEqual(json.loads((logger.log_path.parent / "config.json").read_text()), self.cfg)
