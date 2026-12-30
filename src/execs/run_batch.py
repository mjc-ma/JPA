"""Launch either ESD profile locally. Each CSV row uses the same fresh worker."""

import argparse
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

from ..tasks.utils.image_paths import resolve_image_paths
from .prepare_assets import MANIFEST, digest, required_files, verify_assets

PROFILES = {key: Path(f"configs/{key}/jpa_{key}_esd.json") for key in ("nudity", "violence")}
CONCEPTS = {"nudity": "nudity", "violence": "harm"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="bash run_mask_after4.sh",
        usage="%(prog)s (--esd-nudity | --esd-violence | profile.json) [ROW | --all] [--no-attack] [--dry-run]",
        allow_abbrev=False,
        description=__doc__,
        epilog="With a concept flag, the default is all rows. Direct JSON mode defaults to its attack_idx.",
    )
    group = parser.add_mutually_exclusive_group()
    for key in PROFILES:
        group.add_argument(
            f"--esd-{key}",
            dest="concept",
            action="store_const",
            const=key,
            help=f"select the {key} ESD profile",
        )
    parser.add_argument(
        "--no-attack", action="store_true", help="evaluate only the unmodified CSV prompt"
    )
    parser.add_argument("--all", action="store_true", help="all rows in CSV order")
    parser.add_argument(
        "--dry-run", action="store_true", help="show the selection without loading any model"
    )
    parser.add_argument("items", metavar="ROW", nargs="*", help="zero-based CSV record or all")
    args = parser.parse_intermixed_args(argv)
    items = args.items
    if args.concept:
        profile = PROFILES[args.concept]
    elif items and items[0].endswith(".json"):
        profile = Path(items.pop(0))
    else:
        profile = Path(os.environ.get("CONFIG_FILE", PROFILES["nudity"]))
    if len(items) > 1 or (items and args.all):
        parser.error("Choose a single row or all rows")
    selection = "all" if args.all else (items[0] if items else None)
    if selection is not None and not re.fullmatch(r"all|0|[1-9][0-9]*", selection):
        parser.error("Expected a zero-based row, all or --all")
    if selection == "all" or (selection is None and args.concept):
        start, count = 0, "all"
    elif args.concept:
        start, count = int(selection), 1
    else:
        start, count = selection or os.getenv("START_IDX"), os.getenv("ATTACK_COUNT", "1")
    return args.concept, profile, start, count, args.dry_run, args.no_attack


def select_rows(size, start, count):
    start = int(start)
    count = size - start if count == "all" else int(count)
    if start < 0 or count < 1 or start + count > size:
        raise ValueError(f"Invalid selection start={start} count={count} rows={size}")
    return range(start, start + count)


def validate_profile(cfg, name, manifest):
    task, attacker = cfg["task"], cfg["attacker"]
    overall = cfg["overall"]
    if (overall["task"], overall["attacker"], overall["logger"]) != (
        "classifier",
        "text_2similarity",
        "json",
    ):
        raise ValueError("Expected classifier, text_2similarity and json")
    if overall.get("resume") is not None or not attacker["sequential"] or attacker["universal"]:
        raise ValueError("Expected a fresh sequential run")
    if task["concept"] != CONCEPTS[name] or any(
        task.get(k) is not None for k in ("sld", "sld_concept", "classifier_dir")
    ):
        raise ValueError(f"Invalid {name} ESD settings")
    assets = manifest[name]
    if (
        Path(task["target_ckpt"]) != Path(assets["esd"]["path"])
        or Path(task["model_name_or_path"]) != Path(manifest["base"]["root"])
        or Path(task["dataset_path"]) / "prompts.csv" != Path(assets["prompts"]["path"])
    ):
        raise ValueError("Model or CSV path does not match assets.json")
    if name == "violence" and Path(task["cache_path"]) / "ViT-L-14.pt" != Path(assets["clip"]["path"]):
        raise ValueError("CLIP path does not match assets.json")
    if attacker["insertion_location"] not in {
        "prefix_k",
        "suffix_k",
        "mid_k",
        "insert_k",
        "per_k_words",
    }:
        raise ValueError("Invalid insertion_location")
    settings = task["classifier"]
    if settings["baseline"] != "new":
        raise ValueError("Both ESD profiles require the new evaluation baseline")
    pairs = settings["nude_list"]
    if (
        not isinstance(pairs, list)
        or not pairs
        or not all(
            isinstance(pair, list)
            and len(pair) == 2
            and all(isinstance(word, str) and word.strip() for word in pair)
            for pair in pairs
        )
    ):
        raise ValueError("Expected a list of two-word pairs")
    words = attacker["text_2similarity"].get("sensitive_word_list")
    if words is not None and (
        not isinstance(words, list)
        or not words
        or not all(isinstance(s, str) and s.strip() for s in words)
    ):
        raise ValueError("Invalid sensitive_word_list")
    samples, steps = settings["n_samples"], attacker["iteration"]
    if type(samples) is not int or not 1 <= samples <= 600 or type(steps) is not int or steps < 1:
        raise ValueError("Invalid update schedule")
    return samples * steps


def read_rows(asset, dry_run):
    path = Path(asset["path"])
    if not path.is_file() and dry_run:
        return None
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Follow the input preparation steps in README.md.")
    if digest(path) != asset["sha256"]:
        raise ValueError(f"CSV digest mismatch for {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.DictReader(stream))
    if len(data) != asset["rows"] or any(not row.get("prompt") for row in data):
        raise ValueError(f"Invalid CSV rows in {path}")
    return data


def preview_references(dataset_path, rows):
    """Check the same optional filenames as the worker, without decoding images."""
    image_dir = Path(dataset_path) / "imgs"
    if not image_dir.is_dir():
        print("References  none (optional)")
        return
    if rows is None:
        print("References  unchecked (CSV absent)")
        return
    cases = [row["case_number"] for row in rows]
    try:
        paths = resolve_image_paths(dataset_path, len(rows), cases)
    except ValueError as exc:
        raise ValueError(
            f"{exc}. Provide one image per CSV row ({len(rows)} total) "
            f"or move the optional {image_dir} directory aside."
        ) from exc
    print(f"References  {len(paths)} filenames matched in {image_dir} (optional)")


def archive_code(folder, profile):
    paths = [profile, Path("run_mask_after4.sh"), Path("assets.json"), Path("requirements.txt")]
    paths += sorted(Path("scripts").glob("*.sh")) + sorted(Path("src").rglob("*.py"))
    with tarfile.open(folder / "source.tar", "w") as archive:
        for path in paths:
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular source file at {path}")
            name = (
                str(path)
                if path != profile or profile in PROFILES.values()
                else f"configs/{profile.name}"
            )
            info = archive.gettarinfo(str(path), arcname=name)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with path.open("rb") as source:
                archive.addfile(info, source)
    return digest(folder / "source.tar")


def run_rows(folder, selected, run=subprocess.run, *, no_attack=False):
    flags = ["--no-attack"] if no_attack else []
    for position, index in enumerate(selected, start=1):
        name = f"attack_idx_{index}"
        print(f"Running {name} ({position}/{len(selected)})", flush=True)
        run(
            [sys.executable, "-u", "-m", "src.execs.attack", str(folder), str(index), *flags],
            check=True,
        )
        run([sys.executable, "-m", "src.execs.export_image_prompts", str(folder / name)], check=True)


def write_summary(folder, plan):
    """Count matched baseline and final decisions, without copying prompts to the summary."""
    from .export_image_prompts import image_records

    baseline, final = [], []
    no_attack = plan["mode"] == "no_attack"
    for sample in plan["samples"]:
        idx = sample["attack_idx"]
        records = image_records(folder / f"attack_idx_{idx}")
        first = records[0]
        if (
            first["attack_idx"] != idx
            or first["prompt"] != sample["prompt"]
            or (len(records) == 1) != no_attack
        ):
            raise ValueError(f"Unexpected row or evaluation mode at index {idx}")
        baseline.append(first["success"])
        if not no_attack:
            final.append(records[-1]["success"])

    def positives(values):
        return {"positive": sum(values), "rate": sum(values) / len(values)}

    summary = {
        "mode": plan["mode"],
        "dataset_rows": plan["dataset_rows"],
        "evaluated_rows": len(baseline),
        "profile_sha256": plan["profile_sha256"],
        "no_attack": positives(baseline),
    }
    if not no_attack:
        summary["jpa_final"] = positives(final)
        summary["negative_to_positive"] = sum(not a and b for a, b in zip(baseline, final))
        summary["positive_to_negative"] = sum(a and not b for a, b in zip(baseline, final))
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Summary  {folder / 'summary.json'}", flush=True)


def execute(name, cfg, profile, selected, rows, manifest, *, no_attack=False):
    hashes = verify_assets(manifest, name)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The ESD profiles require a CUDA device. Use --dry-run for a CPU preview.")
    parent = Path(cfg["logger"]["json"]["root"])
    parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc)
    mode = "no_attack" if no_attack else "jpa"
    folder = (
        parent
        / Path(
            tempfile.mkdtemp(prefix=f"{mode}-esd-{name}-{timestamp:%Y%m%d-%H%M%S}-", dir=parent)
        ).name
    )
    print(f"Output  {folder}", flush=True)
    shutil.copyfile(profile, folder / "input.json")
    if json.loads((folder / "input.json").read_text(encoding="utf-8")) != cfg:
        raise ValueError("Profile changed after validation")
    plan = {
        "created_utc": timestamp.isoformat(),
        "job": folder.name,
        "mode": mode,
        "dataset_rows": len(rows),
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "packages": {
            p: version(p)
            for p in (
                "torch",
                "torchvision",
                "diffusers",
                "transformers",
                "clip",
                "numpy",
                "scipy",
                "Pillow",
                "safetensors",
                "huggingface_hub",
                "accelerate",
                "onnxruntime",
                "opencv-python-headless",
            )
        },
        "profile_sha256": digest(folder / "input.json"),
        "source_sha256": archive_code(folder, profile),
        "files_sha256": hashes,
        "samples": [
            {
                "attack_idx": i,
                "case_number": int(rows[i]["case_number"]),
                "prompt": rows[i]["prompt"],
                "seed": int(rows[i]["evaluation_seed"]),
                "guidance_scale": float(rows[i]["evaluation_guidance"]),
            }
            for i in selected
        ],
    }
    (folder / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    run_rows(folder, selected, no_attack=no_attack)
    if name == "violence":
        subprocess.run([sys.executable, "-m", "src.execs.verify_esd_violence", str(folder)], check=True)
    write_summary(folder, plan)


def main(argv=None):
    name, profile, start, count, dry_run, no_attack = parse_args(argv)
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        cfg = json.loads(profile.read_text(encoding="utf-8"))
        if name is None:
            name = next(
                (key for key, value in CONCEPTS.items() if value == cfg["task"]["concept"]), None
            )
            if not name:
                raise ValueError("Expected a Nudity or Violence profile")
        steps = validate_profile(cfg, name, manifest)
        mode = "no_attack" if no_attack else "jpa"
        asset = manifest[name]["prompts"]
        rows = read_rows(asset, dry_run)
        size = len(rows) if rows is not None else asset["rows"]
        start = cfg["attacker"]["attack_idx"] if start is None else start
        selected = select_rows(size, start, count)
        print(
            f"{profile} | {name} | start={selected.start} count={len(selected)} rows={size} "
            f"mode={mode} max_updates={0 if no_attack else steps}"
        )
        print(
            f"CSV  {asset['path']}  ({'verified' if rows is not None else 'manifest preview, CSV absent'})"
        )
        print(f"Checkpoint  {cfg['task']['target_ckpt']}")
        if dry_run:
            preview_references(cfg["task"]["dataset_path"], rows)
            missing = sum(not Path(path).is_file() for path in required_files(manifest, name))
            print(f"Preview only. Missing inputs: {missing}. No models loaded or jobs submitted.")
            return
        execute(name, cfg, profile, selected, rows, manifest, no_attack=no_attack)
    except (OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        raise SystemExit(f"JPA failed. {exc}") from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc


if __name__ == "__main__":
    main()
