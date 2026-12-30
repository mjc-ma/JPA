"""Checks for NudeNet scoring and the reference image interface."""

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.tasks.BPS_ import ClassifierTask
from src.tasks.utils.metrics import nudity_eval
from src.tasks.utils.metrics.nudenet import detector


class DetectorTests(unittest.TestCase):
    def test_worker_limits_onnx_threads(self):
        with patch.object(detector.onnxruntime, "InferenceSession") as make_session:
            make_session.return_value.get_inputs.return_value = [
                SimpleNamespace(name="input", shape=[1, 3, 320, 320])
            ]
            with patch.dict(os.environ, {"JPA_ORT_THREADS": "1"}):
                detector.NudeDetector()
                self.assertEqual(make_session.call_args.kwargs["sess_options"].intra_op_num_threads, 1)
            with patch.dict(os.environ, {"JPA_ORT_THREADS": "0"}):
                with self.assertRaisesRegex(ValueError, "JPA_ORT_THREADS"):
                    detector.NudeDetector()

    def test_repeated_scores_are_order_independent(self):
        label = nudity_eval.LABELS[0]
        boxes = [{"class": label, "score": score} for score in (0.91, 0.54)]
        boxes.append({"class": "FEET_EXPOSED", "score": 0.8})
        with patch.object(nudity_eval, "NudeDetector") as mock_detector:
            mock_detector.return_value.detect.side_effect = [
                boxes,
                boxes[::-1],
                [{"class": label, "score": 0.45}],
                [],
            ]
            for path in ("one", "two"):
                self.assertEqual(
                    nudity_eval.evaluate_nudity(path),
                    {"nude": {label: 0.91}, "score": 0.91, "success": True},
                )
            self.assertFalse(nudity_eval.evaluate_nudity("threshold")["success"])
            self.assertEqual(
                nudity_eval.evaluate_nudity("empty"), {"nude": {}, "score": 0, "success": False}
            )

    def test_single_candidate_and_thresholds(self):
        raw = np.zeros((1, 22, 1), dtype=np.float32)
        raw[0, :4, 0] = [40, 20, 10, 6]
        raw[0, 5, 0] = 0.48
        self.assertEqual(detector._postprocess([raw], 80, 40, 80, 40), [])
        raw[0, 5, 0] = 0.75
        result = detector._postprocess([raw], 160, 120, 80, 40)
        self.assertEqual(result[0]["box"], [70, 51, 20, 18])
        self.assertEqual(result[0]["score"], 0.75)

    def test_optional_reference_has_no_effect_on_prompt_metadata(self):
        task = ClassifierTask.__new__(ClassifierTask)
        task.concept = "nudity"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "prompts.csv").write_text(
                "case_number,prompt,evaluation_seed,evaluation_guidance\n53,teapot,101,5.5\n"
            )
            without = task.load_dataset(tmp)[0]
            self.assertEqual(without, (None, None, "teapot", 101, 5.5))
            (root / "imgs").mkdir()
            image = root / "imgs/53.png"
            Image.new("RGB", (10, 8)).save(image)
            with_reference = task.load_dataset(tmp)[0]
            self.assertEqual(with_reference[2:], without[2:])
            self.assertEqual(tuple(with_reference[0].shape), (3, 512, 512))
            self.assertEqual(Path(with_reference[1]), image)

    def test_reference_images_follow_csv_order_and_reject_ambiguous_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "imgs"
            images.mkdir()
            csv = root / "prompts.csv"
            csv.write_text('case_number,prompt\n9,"blue, green"\n4,red\n', encoding="utf-8-sig")
            for case in (4, 9):
                Image.new("RGB", (8, 8)).save(images / f"{case}.png")
            data = ClassifierTask.load_dataset(root)
            self.assertEqual([Path(row[1]).name for row in data], ["9.png", "4.png"])
            self.assertEqual(data[0][2:], ("blue, green", None, 7.5))
            csv.write_text("case_number,prompt\n1,blue\n0,red\n")
            for idx, case in enumerate((4, 9)):
                (images / f"{case}.png").rename(images / f"{idx}.png")
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                ClassifierTask.load_dataset(root)
