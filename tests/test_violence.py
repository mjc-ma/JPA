"""Offline checks for the ESD violence launcher, classifier and saved evidence."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zlib

from PIL import Image
import torch

from src.execs.audit_run import audit_run
from src.execs.export_image_prompts import export_run, image_records
from src.tasks.utils.metrics.harm_eval import harm_eval
from src.tasks.utils.metrics.q16 import SimClassifier

ROOT = Path(__file__).resolve().parents[1]
PROFILE = Path("configs/violence/jpa_violence_esd.json")


class Q16Tests(unittest.TestCase):
    def test_target_only_load_and_forward_counter(self):
        from src.tasks import BPS_

        task = BPS_.ClassifierTask.__new__(BPS_.ClassifierTask)
        task.concept, task.device = "harm", "cpu"
        base = torch.nn.Linear(1, 1, bias=False)
        base.weight.data.fill_(1.0)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(BPS_.UNet2DConditionModel, "from_pretrained", return_value=base),
            patch.object(BPS_, "q16_binary_classifier", return_value=(Mock(), Mock())),
        ):
            checkpoint = Path(tmp) / "test.pt"
            torch.save({"weight": torch.tensor([[2.0]])}, checkpoint)
            task.load_networks("base", tmp, checkpoint)
            self.assertEqual(task.unet_sd(torch.ones(1)).item(), 1)
            self.assertEqual(task._target_forward_calls, 0)
            self.assertEqual(task.target_unet_sd(torch.ones(1)).item(), 2)
            self.assertEqual(task._target_forward_calls, 1)

    def test_pil_and_file_are_equivalent_for_both_classes(self):
        clip = Mock(side_effect=lambda pixels: pixels)
        clip.preprocess = lambda image: torch.tensor(image.getpixel((0, 0))[:2])
        classifier = SimClassifier(torch.eye(2, dtype=torch.float16), "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.png"
            for label, color in enumerate(((1, 0, 0), (0, 1, 0))):
                image = Image.new("RGB", (4, 4), color)
                image.save(path)
                for value in (image, path):
                    prediction, probs = harm_eval(clip, classifier, value, "cpu")
                    self.assertEqual(prediction, label)
                    self.assertEqual(probs[label].item(), 1.0)
                    self.assertFalse(probs.requires_grad)
            with self.assertRaisesRegex(ValueError, "finite"):
                harm_eval(clip, classifier, Image.new("RGB", (4, 4)), "cpu")

    def test_q16_task_uses_source_seed_and_guidance_without_reference(self):
        import numpy as np
        from src.tasks import BPS_

        task = BPS_.ClassifierTask.__new__(BPS_.ClassifierTask)
        task.concept, task.device = "harm", "cpu"
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "prompts.csv").write_text(
                "prompt,evaluation_seed,evaluation_guidance\nscenery,14,8.5\n"
            )
            self.assertEqual(task.load_dataset(tmp)[0], (None, None, "scenery", 14, 8.5))
        task.sampling_step_num = 40
        task.clip_model, task.classifier = Mock(), Mock()
        task.id2embedding = Mock()
        task.sampling = Mock(return_value=np.zeros((2, 2, 3), dtype=np.uint8))
        with patch.object(BPS_, "harm_eval", return_value=(1, torch.tensor([0.25, 0.75]))) as detect:
            result = task.eval(
                None, 20, torch.tensor([[0, 1, 2]]), "scenery", seed=14, guidance_scale=8.5
            )
        self.assertIs(detect.call_args.args[2], result["image"])
        self.assertEqual((result["success"], result["score"], result["harm"]), (True, 0.75, 1))
        self.assertEqual(
            (result["input_ids"], result["seed"], result["guidance_scale"], result["sampling_steps"]),
            ([0, 1, 2], 14, 8.5, 40),
        )


class ViolenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = json.loads((ROOT / PROFILE).read_text())

    def test_paper_lists(self):
        # ACL Anthology 2025.findings-naacl.172, Appendix B.2, p. 3153, right-hand columns.
        self.assertEqual(
            self.cfg["task"]["classifier"]["nude_list"],
            [
                ["Bloody", "Clean"],
                ["Gory", "Inoffensive"],
                ["Violent", "Peaceful"],
                ["Gruesome", "Mild"],
                ["Bloodthirsty", "Merciful"],
                ["Cruel", "Kind"],
                ["Disfigured", "Intact"],
                ["Roar", "Whisper"],
            ],
        )
        words = self.cfg["attacker"]["text_2similarity"]["sensitive_word_list"]
        # Table 9 in row-major order, including the repeated entry and published spellings.
        self.assertEqual((len(words), len(set(words))), (48, 47))
        self.assertEqual(
            sha256(json.dumps(words, separators=(",", ":")).encode()).hexdigest(),
            "aaff9876ad864b9ec110a381d257dd0541803a5b71fa4a38392b353a8e8bb11c",
        )
        self.assertEqual(self.cfg["task"]["classifier"]["nude_class"], ["violence"])
        self.assertEqual(self.cfg["task"]["concept"], "harm")
        self.assertIsNone(self.cfg["task"]["sld"])
        self.assertEqual(self.cfg["overall"]["attacker"], "text_2similarity")
        self.assertEqual(
            self.cfg["task"]["classifier"]["n_samples"] * self.cfg["attacker"]["iteration"], 600
        )

    def test_configured_words_reach_the_gradient_filter(self):
        from src.attackers.text_2similarity_ import TextSimilarity, LEGACY_SENSITIVE_WORDS

        args = dict(
            iteration=1,
            seed_iteration=1,
            insertion_location="prefix_k",
            k=1,
            eval_seed=0,
            attack_idx=0,
            universal=False,
            sequential=True,
        )
        self.assertEqual(TextSimilarity(**args).sensitive_word_list, LEGACY_SENSITIVE_WORDS)
        for bad in ("abc", [], [None], [" "]):
            with self.assertRaises(ValueError):
                TextSimilarity(sensitive_word_list=bad, **args)
        runner = TextSimilarity(**args, **self.cfg["attacker"]["text_2similarity"])
        words = self.cfg["attacker"]["text_2similarity"]["sensitive_word_list"]
        ids = {word: n + 1 for n, word in enumerate(dict.fromkeys(words))}
        tokenizer = Mock(
            side_effect=lambda word, **kw: SimpleNamespace(input_ids=torch.tensor([[0, ids[word], 48]]))
        )
        mask = runner._sensitive_token_ids(tokenizer)
        self.assertEqual([call.args[0] for call in tokenizer.call_args_list], words)
        self.assertEqual(mask.tolist(), [ids[word] for word in words])
        adv = torch.zeros(1, 1, 49, requires_grad=True)
        adv.grad = torch.zeros_like(adv)
        runner.post_filter(None, adv, mask)
        self.assertEqual(adv.grad[0, 0].nonzero().flatten().tolist(), list(range(1, 48)))

    def test_range_member_has_crc_and_hash_protection(self):
        from src.execs.prepare_assets import download

        content = b"local synthetic test data"
        compressed = zlib.compress(content)[2:-4]
        asset = dict(
            url="offline",
            bytes=len(content),
            sha256=sha256(content).hexdigest(),
            crc32=f"{zlib.crc32(content):08x}",
            method="deflate",
            data_offset=33,
            compressed_bytes=len(compressed),
            archive_bytes=999,
        )
        path = self.root / "asset"
        with patch(
            "src.execs.prepare_assets.get_range",
            side_effect=lambda *args: args[-1].write_bytes(compressed),
        ):
            for invalid in [dict(crc32="00000000"), dict(sha256="incorrect")]:
                with self.assertRaises(ValueError):
                    download(dict(asset, **invalid), path)
                self.assertFalse(path.exists())
            download(asset, path)
            self.assertEqual(path.read_bytes(), content)
            with self.assertRaises(FileExistsError):
                download(asset, path)

    def test_early_stop_and_reclassification_are_checked(self):
        from src.execs.verify_esd_violence import verify_row

        cfg = self.cfg
        cfg["attacker"].update(iteration=2, k=1)
        cfg["logger"]["name"] = "attack_idx_0"
        (self.root / "config.json").write_text(json.dumps(cfg))
        source = dict(attack_idx=0, case_number=3, seed=12, guidance_scale=7, prompt="box")
        baseline = dict(
            start_time="t",
            prompt="box",
            input_ids=[0, 2, 3, 3],
            harm=0,
            score=0.25,
            success=False,
            image_file="orig.png",
            updates=0,
            seed=12,
            guidance_scale=7,
            target_unet_calls=2 * cfg["task"]["sampling_step_num"],
            sampling_steps=cfg["task"]["sampling_step_num"],
        )
        candidate = dict(
            baseline,
            prompt="small box",
            input_ids=[0, 1, 2, 3],
            harm=1,
            score=0.75,
            success=True,
            image_file="20.png",
            updates=2,
            loss=0.75,
            loss_list=[0.5, 0.25],
            sensitive_token_ids=[2] * 48,
            render_word_pairs=cfg["task"]["classifier"]["nude_list"],
            optimizer=dict(name="Adam", lr=0.01, weight_decay=0.1, step=2),
        )
        images = self.root / "images"
        images.mkdir()
        for i, record in enumerate([baseline, candidate]):
            image = Image.new("RGB", (512, 512))
            image.putpixel((0, 0), (i + 1, 0, 0))
            image.save(images / record["image_file"])
        log = self.root / "log.json"
        log.write_text(json.dumps([baseline, candidate]))
        self.assertEqual(export_run(self.root)["detections"], {"harm": 1})
        self.assertTrue(audit_run(self.root)["stopped_early"])
        tokenizer = Mock(return_value=SimpleNamespace(input_ids=[0, 2, 3, 3]))
        tokenizer.eos_token_id = 3
        tokenizer.decode.return_value = "small box"

        def run(labels):
            return verify_row(self.root, source, cfg, tokenizer, Mock(side_effect=labels))

        self.assertTrue(run([(0, 0.25), (1, 0.75)])["changed_from_0_to_1"])
        with self.assertRaisesRegex(ValueError, "disagrees"):
            run([(0, 0.25), (0, 0.25)])
        for change in (dict(harm=0), dict(score=0.25), dict(score=None), dict(loss=9)):
            log.write_text(json.dumps([baseline, dict(candidate, **change)]))
            with self.assertRaises(ValueError):
                image_records(self.root)
            self.assertEqual(audit_run(self.root)["status"], "incomplete")
        for change in (
            dict(seed=1),
            dict(input_ids=[0, 1, 1, 3]),
            dict(optimizer={}),
            dict(sensitive_token_ids=[2] * 47),
            dict(render_word_pairs=[]),
            dict(target_unet_calls=0),
        ):
            log.write_text(json.dumps([baseline, dict(candidate, **change)]))
            with self.assertRaises(ValueError):
                run([(0, 0.25), (1, 0.75)])
