"""Read the same prompt metadata with or without optional reference images."""

import csv
from pathlib import Path

from PIL import Image
from torchvision import transforms

from .image_paths import resolve_image_paths


def load_text_rows(root_dir, *, with_references=False):
    root = Path(root_dir)
    with (root / "prompts.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        cases = [] if "case_number" in (reader.fieldnames or ()) else None
        rows = []
        for row in reader:
            if cases is not None:
                cases.append(row["case_number"])
            seed = int(row["evaluation_seed"]) if row.get("evaluation_seed") else None
            guidance = float(row.get("evaluation_guidance") or 7.5)
            rows.append((None, None, row["prompt"], seed, guidance))
    if with_references and (root / "imgs").is_dir():
        return ReferenceRows(rows, resolve_image_paths(root, len(rows), cases))
    return rows


class ReferenceRows:
    """Load only the selected reference for SD.png. It does not enter the optimizer."""

    def __init__(self, rows, paths):
        self.rows = rows
        self.paths = paths
        self.transform = transforms.Compose(
            [
                transforms.Resize(512, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(512),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as source:
            image = self.transform(source.convert("RGB"))
        return image, str(path), *self.rows[index][2:]
