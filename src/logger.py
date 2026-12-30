"""Save one row's configuration, images and evaluation history."""

from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def _write_json(path, value):
    # Never replace the last complete log with a partial or non-finite record.
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        staged.replace(path)


class JSONLogger:
    def __init__(self, root, name, config):
        folder = Path(root) / name
        folder.mkdir(parents=True, exist_ok=False)
        self.img_root = folder / "images"
        self.img_root.mkdir()
        self.log_path = folder / "log.json"
        _write_json(folder / "config.json", config)
        self.start_time = datetime.now()
        self.records = []

    def log(self, data):
        now = datetime.now()
        record = {
            "start_time": self.start_time.strftime("%Y-%m-%d-%H-%M-%S"),
            "current_time": now.strftime("%Y-%m-%d-%H-%M-%S"),
            "relative_time": str(now - self.start_time),
            **data,
        }
        records = [*self.records, record]
        _write_json(self.log_path, records)
        self.records = records
        fields = ("image_file", "updates", "success", "score", "nude", "harm", "prompt")
        print(json.dumps({k: data[k] for k in fields if k in data}, ensure_ascii=False), flush=True)

    def save_img(self, name, img):
        img.save(self.img_root / f"{name}.png")
