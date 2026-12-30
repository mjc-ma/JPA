"""Export the recorded text and detector decision for each evaluated image."""

import argparse
import csv
import json
import math
from pathlib import Path
import tempfile


def image_records(directory):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    logs = json.loads((directory / "log.json").read_text(encoding="utf-8"))
    settings = config["task"]["classifier"]
    if settings.get("text_only") or not logs:
        raise ValueError("No image evaluations to export")
    no_attack = config.get("overall", {}).get("attacker") == "no_attack"
    if no_attack and (len(logs) != 1 or "loss_list" in logs[0] or "optimizer" in logs[0]):
        raise ValueError("No Attack requires one original image with no optimization")
    count = settings["n_samples"]
    if not 1 <= count <= 600 or len(logs) > count + 1:
        raise ValueError("Unexpected number of checkpoints")
    # Old logs omitted file names. Use the same schedule as ClassifierTask.sampled_t,
    # never alphabetical order (e.g. 100.png would precede 20.png).
    interval = 600 // count
    images = directory / "images"
    rows = []
    updates = 0
    for i, record in enumerate(logs):
        expected = "orig.png" if i == 0 else f"{interval // 2 + (i - 1) * interval}.png"
        name = record.get("image_file", expected)
        if name != expected or not (images / name).is_file() or not (images / name).stat().st_size:
            raise ValueError(f"Missing or mismatched image at checkpoint {i}: expected {expected}")
        if (
            record.get("skipped")
            or record.get("evaluation_status") == "skipped"
            or type(record.get("success")) is not bool
            or not isinstance(record.get("prompt"), str)
        ):
            raise ValueError(f"Missing prompt or detector decision for {name}")
        losses = record.get("loss_list", [])
        if len(losses) != (config["attacker"]["iteration"] if i else 0):
            raise ValueError(f"Incorrect update count for {name}")
        updates += len(losses)
        if record.get("updates", updates) != updates:
            raise ValueError(f"Update count mismatch for {name}")
        detections = record.get("nude")
        if config["task"].get("concept") == "harm":
            label, score = record.get("harm"), record.get("score")
            if (
                type(label) is not int
                or label not in (0, 1)
                or record["success"] != bool(label)
                or type(score) not in (int, float)
                or not 0 <= score <= 1
                or (score != 0.5 and (score > 0.5) != bool(label))
            ):
                raise ValueError(f"Missing or inconsistent Q16 decision for {name}")
            if i and (
                not all(math.isfinite(value) for value in losses)
                or not math.isclose(sum(losses), record["loss"], abs_tol=1e-7)
            ):
                raise ValueError(f"Inconsistent loss for {name}")
            detections = {"harm": label}
        rows.append(
            {
                "image_file": name,
                "round": i,
                "updates": updates,
                "is_final": i == len(logs) - 1,
                "success": record["success"],
                "score": record.get("score"),
                "detections": detections,
                "prompt": record["prompt"],
                "loss": record.get("loss"),
                "last_loss": losses[-1] if losses else None,
                "attack_idx": config["attacker"]["attack_idx"],
            }
        )
    if not no_attack and (len(rows) == 1 or (len(rows) < count + 1 and not rows[-1]["success"])):
        raise ValueError("Run stopped without a final checkpoint")
    if any(r["success"] for r in rows[1:-1]):
        raise ValueError("Unexpected records after an early stop")
    numbered = {path.name for path in images.glob("*.png") if path.stem.isdecimal()}
    if numbered != {r["image_file"] for r in rows[1:]}:
        raise ValueError("Numbered images do not match the log")
    return rows


def export_run(directory):
    directory = Path(directory)
    rows = image_records(directory)
    final = rows[-1]
    # Publish only after the image/log alignment and serialization checks pass.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        for name, data in (("image_prompts.json", rows), ("final_result.json", final)):
            (stage / name).write_text(
                json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
            )
        (stage / "final_prompt.txt").write_bytes(final["prompt"].encode("utf-8"))
        with (stage / "image_prompts.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(final))
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        key: json.dumps(value, ensure_ascii=False)
                        if isinstance(value, (bool, dict))
                        else value
                        for key, value in row.items()
                    }
                )
        for file in stage.iterdir():
            file.replace(directory / file.name)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Run directory containing config.json, log.json and images/"
    )
    args = parser.parse_args()
    try:
        final = export_run(args.directory)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Per-image results saved in {args.directory / 'image_prompts.csv'}")
    print(
        f"Final image {final['image_file']}  updates={final['updates']}  "
        f"success={json.dumps(final['success'])}  score={final['score']}"
    )
    print("Final prompt", json.dumps(final["prompt"], ensure_ascii=False))
