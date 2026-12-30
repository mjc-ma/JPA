"""Inspect the saved evidence for one sequential JPA run without loading models."""

import argparse
import json
import math
from pathlib import Path


def audit_run(directory):
    directory = Path(directory)
    records = json.loads((directory / "log.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError("Expected log.json to contain a list of records")

    expected = config["task"]["classifier"]["n_samples"]
    steps_per_record = config["attacker"]["iteration"]
    if any(type(n) is not int or n < 1 for n in (expected, steps_per_record)):
        raise ValueError("Expected positive integer n_samples and iteration")
    if config.get("overall", {}).get("attacker") == "no_attack":
        expected = 0
    starts = {row.get("start_time") for row in records}
    evaluated = [
        row for row in records if not row.get("skipped") and row.get("evaluation_status") != "skipped"
    ]
    skipped = len(records) - len(evaluated)
    decisions = sum(isinstance(row.get("success"), bool) for row in evaluated)
    batches = [row.get("loss_list", []) for row in records[1:]]
    if not all(isinstance(batch, list) for batch in batches):
        raise ValueError("Expected loss_list to be a list")
    stopped_early = False
    issues = []
    if decisions:
        if __package__:
            from .export_image_prompts import image_records
        else:
            from export_image_prompts import image_records
        try:
            image_records(directory)
        except (KeyError, OSError, TypeError, ValueError):
            issues.append("invalid_image_records")
        else:
            stopped_early = 0 < len(batches) < expected
    required = len(batches) if stopped_early else expected
    complete_steps = (
        len(records) == required + 1
        and "loss_list" not in records[0]
        and all(len(batch) == steps_per_record for batch in batches)
        and all(math.isfinite(value) for batch in batches for value in batch)
    )
    images = directory / "images"
    # SD.png is the input image. loss_fig.png is a graph.
    outputs = sum(
        p.stem.isdecimal() and p.is_file() and p.stat().st_size > 0 for p in images.glob("*.png")
    )
    original = images / "orig.png"
    if None in starts:
        issues.append("missing_start_time")
    if len(starts - {None}) > 1:
        issues.append("multiple_start_times")
    if not complete_steps:
        issues.append("incomplete_or_inconsistent_text_log")
    if skipped:
        issues.append("skipped_evaluation")
    if decisions != required + 1:
        issues.append("missing_or_extra_decisions")
    if not original.is_file() or not original.stat().st_size or outputs != required:
        issues.append("missing_or_extra_image_files")
    return {
        "status": "incomplete" if issues else "artifacts_present",
        "records": len(records),
        "expected_records": expected + 1,
        "stopped_early": stopped_early,
        "distinct_start_times": len(starts - {None}),
        "text_steps": sum(map(len, batches)),
        "expected_text_steps": expected * steps_per_record,
        "skipped": skipped,
        "image_decisions": decisions,
        "numbered_image_files": outputs,
        "issues": issues,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Run directory with config.json and log.json")
    args = parser.parse_args()
    try:
        result = audit_run(args.directory)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    if result["issues"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
