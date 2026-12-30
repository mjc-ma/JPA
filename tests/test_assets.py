"""Offline checks for the two published prompt tables and one-command setup."""

from contextlib import redirect_stdout
import csv
from io import StringIO
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.execs import prepare_assets as assets
from src.execs.run_batch import PROFILES


class AssetTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(assets.MANIFEST.read_text(encoding="utf-8"))

    def test_bundled_csvs_match_profiles_and_have_stable_indices(self):
        with patch.object(assets, "download") as fetch:
            verified = assets.verify_assets(self.manifest, "all", prompts_only=True)
        fetch.assert_not_called()
        self.assertEqual(len(verified), 2)
        for name, size in (("nudity", 142), ("violence", 756)):
            cfg = json.loads((assets.ROOT / PROFILES[name]).read_text(encoding="utf-8"))
            table = Path(cfg["task"]["dataset_path"]) / "prompts.csv"
            self.assertIn(str(table), verified)
            path = assets.ROOT / table
            self.assertFalse(path.is_symlink())
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), size)
            self.assertEqual(len({int(row["case_number"]) for row in rows}), size)
            self.assertTrue(
                all(
                    row["prompt"]
                    and int(row["evaluation_seed"]) >= 0
                    and float(row["evaluation_guidance"]) > 0
                    for row in rows
                )
            )
            if name == "violence":
                self.assertEqual(int(rows[281]["case_number"]), 881)

    def test_shared_model_and_missing_files(self):
        files = list(assets.selected_assets(self.manifest, "all"))
        by_path = {entry["path"]: entry for entry in files}
        self.assertEqual(len(files), len(by_path))
        single = [set(assets.required_files(self.manifest, name)) for name in PROFILES]
        self.assertEqual(set(by_path), single[0] | single[1])
        base = self.manifest["base"]
        shared = {f"{base['root']}/{key}" for key in base["sha256"]}
        self.assertEqual(single[0] & single[1], shared)
        for path in shared:
            self.assertIn(f"/resolve/{base['revision']}/", by_path[path]["url"])
            self.assertGreater(by_path[path]["bytes"], 0)

        with tempfile.TemporaryDirectory() as temp, patch.object(assets, "download") as fetch:
            root = Path(temp)
            with self.assertRaises(FileNotFoundError):
                assets.verify_assets(self.manifest, "all", root=root)
            fetch.assert_not_called()
            self.assertEqual(list(root.iterdir()), [])
            present = root / files[0]["path"]
            present.parent.mkdir(parents=True)
            present.write_bytes((assets.ROOT / files[0]["path"]).read_bytes())
            with redirect_stdout(StringIO()):
                assets.verify_assets(self.manifest, "all", root=root, fetch=True)
            self.assertEqual(
                [c.args[1] for c in fetch.call_args_list], [root / f["path"] for f in files[1:]]
            )

    def test_resume_incomplete_transfer_and_verify_assembled_file(self):
        raw = b"abcdefghij"
        entry = dict(url="offline", bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        fetched = []

        def fetch(url, start, end, total, path):
            self.assertEqual(total, len(raw))
            fetched.append(start)
            if len(fetched) == 2:
                path.write_bytes(b"x")
                raise OSError("simulated interruption")
            path.write_bytes(raw[start:end])

        with (
            tempfile.TemporaryDirectory() as temp,
            redirect_stdout(StringIO()),
            patch.object(assets, "CHUNK_SIZE", 4),
            patch.object(assets, "get_range", side_effect=fetch),
        ):
            target = Path(temp) / "model"
            with self.assertRaisesRegex(OSError, "interruption"):
                assets.download(entry, target, workers=1)
            self.assertFalse(target.exists())
            assets.download(entry, target, workers=1)
            self.assertEqual(fetched, [0, 4, 4, 8])
            self.assertEqual(target.read_bytes(), raw)
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_corrupt_parallel_transfer_cannot_publish_a_file(self):
        raw = b"abcdefghij"
        entry = dict(url="offline", bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())

        def corrupt(url, start, end, total, path):
            path.write_bytes(b"?" * (end - start))

        with (
            tempfile.TemporaryDirectory() as temp,
            redirect_stdout(StringIO()),
            patch.object(assets, "CHUNK_SIZE", 4),
            patch.object(assets, "get_range", side_effect=corrupt),
        ):
            target = Path(temp) / "model"
            with self.assertRaisesRegex(ValueError, "Unexpected contents"):
                assets.download(entry, target)
            self.assertEqual(list(Path(temp).iterdir()), [])
