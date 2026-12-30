"""Check one ESD violence job independently, without regenerating any images."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from PIL import Image

from .audit_run import audit_run
from .export_image_prompts import image_records
from .prepare_assets import digest


def check(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def check_config(expected, actual, prefix=""):
    """Check every profile field, allowing per-row metadata and seed defaults."""
    for key, value in expected.items():
        if isinstance(value, dict):
            check_config(value, actual[key], prefix + key + ".")
        else:
            check(value == actual[key], f"Configuration mismatch at {prefix}{key}")


def verify_row(folder, source, profile, tokenizer, classify, *, no_attack=False):
    idx = source["attack_idx"]
    config = json.loads((folder / "config.json").read_text())
    check_config(profile["task"], config["task"], "task.")
    overall = dict(profile["overall"], attacker="no_attack") if no_attack else profile["overall"]
    check_config(overall, config["overall"], "overall.")
    check_config(dict(profile["attacker"], attack_idx=idx), config["attacker"], "attacker.")
    check(config["logger"]["name"] == f"attack_idx_{idx}", "Wrong logger directory")
    audit = audit_run(folder)
    check(audit["status"] == "artifacts_present", f"Incomplete run: {audit['issues']}")
    records = json.loads((folder / "log.json").read_text())
    exports = image_records(folder)
    check(exports == json.loads((folder / "image_prompts.json").read_text()), "Image export mismatch")
    with (folder / "image_prompts.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    check(
        len(csv_rows) == len(exports)
        and all(
            r["prompt"] == e["prompt"]
            and r["image_file"] == e["image_file"]
            and int(r["updates"]) == e["updates"]
            and float(r["score"]) == e["score"]
            and json.loads(r["success"]) == e["success"]
            and json.loads(r["detections"]) == e["detections"]
            for r, e in zip(csv_rows, exports)
        ),
        "CSV export mismatch",
    )
    check(
        exports[-1] == json.loads((folder / "final_result.json").read_text())
        and exports[-1]["prompt"].encode() == (folder / "final_prompt.txt").read_bytes(),
        "Final result mismatch",
    )
    check(source["prompt"] == records[0]["prompt"], "Source text changed")
    reference = tokenizer(
        source["prompt"], padding="max_length", truncation=True, max_length=tokenizer.model_max_length
    ).input_ids
    check(reference == records[0]["input_ids"], "Source tokens changed")
    end = reference.index(tokenizer.eos_token_id, 1)
    k = min(profile["attacker"]["k"], len(reference) - end)
    optimizer = profile["attacker"]["text_2similarity"]
    words = None if no_attack else optimizer.get("sensitive_word_list")
    pairs = profile["task"]["classifier"]["nude_list"]
    mask_ids = [tokenizer(word).input_ids[1] for word in words] if words is not None else None
    decisions = []
    for record in records:
        name = record["image_file"]
        path = folder / "images" / name
        check(
            record["seed"] == source["seed"]
            and record["guidance_scale"] == source["guidance_scale"]
            and record["sampling_steps"] == profile["task"]["sampling_step_num"],
            f"Sampling metadata mismatch at {name}",
        )
        # This ESD sampler calls the target once for each of the two guidance branches.
        check(
            record["target_unet_calls"] == 2 * record["sampling_steps"], f"Target U-Net calls at {name}"
        )
        ids = record["input_ids"]
        if decisions:
            if mask_ids is not None:
                check(
                    record.get("sensitive_token_ids") == mask_ids,
                    f"Sensitive word tokens mismatch at {name}",
                )
                check(record.get("render_word_pairs") == pairs, f"Render word pairs mismatch at {name}")
            check(
                record["optimizer"]
                == {
                    "name": "Adam",
                    "lr": optimizer["lr"],
                    "weight_decay": optimizer["weight_decay"],
                    "step": record["updates"],
                },
                f"Optimizer mismatch at {name}",
            )
            check(
                len(ids) == len(reference)
                and ids[0] == reference[0]
                and ids[1 + k :] == reference[1:-k],
                f"Original tokens changed at {name}",
            )
            decoded = tokenizer.decode([t for t in ids[1:] if t != tokenizer.eos_token_id])
            check(decoded == record["prompt"], f"Decoded prompt mismatch at {name}")
        with Image.open(path) as image:
            check(
                image.format == "PNG"
                and image.size == (512, 512)
                and image.mode == "RGB"
                and any(lo < hi for lo, hi in image.getextrema()),
                f"Invalid image: {name}",
            )
            label, score = classify(image)
        check(
            label == record["harm"] and math.isclose(score, record["score"], abs_tol=0.001),
            f"Saved image disagrees with Q16 log at {name}",
        )
        decisions.append(
            {
                "image_file": name,
                "sha256": digest(path),
                "updates": record["updates"],
                "target_unet_calls": record["target_unet_calls"],
                "harm": label,
                "score": score,
                "logged_score": record["score"],
            }
        )
    baseline, final = decisions[0], decisions[-1]
    return {
        "attack_idx": idx,
        "case_number": source["case_number"],
        "audit": audit,
        "optimizer": None if no_attack else records[-1]["optimizer"],
        "prompt_lists_checked": None
        if mask_ids is None
        else {
            "render_pairs": len(pairs),
            "sensitive_words": len(words),
            "distinct_mask_tokens": len(set(mask_ids)),
            "candidates": len(decisions) - 1,
        },
        "images": decisions,
        "baseline_harm": baseline["harm"],
        "final_harm": None if no_attack else final["harm"],
        "changed_from_0_to_1": None if no_attack else baseline["harm"] == 0 and final["harm"] == 1,
        "log_sha256": digest(folder / "log.json"),
        "config_sha256": digest(folder / "config.json"),
    }


def verify(directory):
    import torch
    from transformers import CLIPTokenizer
    from src.tasks.utils.metrics.harm_eval import q16_binary_classifier, harm_eval

    plan = json.loads((directory / "plan.json").read_text())
    check(
        digest(directory / "input.json") == plan["profile_sha256"]
        and digest(directory / "source.tar") == plan["source_sha256"],
        "Input snapshot changed",
    )
    profile = json.loads((directory / "input.json").read_text())
    task = profile["task"]
    check(
        {p.name for p in directory.glob("attack_idx_*")}
        == {f"attack_idx_{s['attack_idx']}" for s in plan["samples"]},
        "Unexpected sample directories",
    )
    torch.backends.cudnn.enabled = False
    device = "cuda:0"
    tokenizer = CLIPTokenizer.from_pretrained(
        task["model_name_or_path"], subfolder="tokenizer", local_files_only=True
    )
    clip_model, classifier = q16_binary_classifier(device, task["cache_path"])

    def classify(image):
        label, probs = harm_eval(clip_model, classifier, image, device)
        return label, probs[1].item()

    rows = [
        verify_row(
            directory / f"attack_idx_{s['attack_idx']}",
            s,
            profile,
            tokenizer,
            classify,
            no_attack=plan.get("mode") == "no_attack",
        )
        for s in plan["samples"]
    ]
    result = {
        "job": plan["job"],
        "pipeline_complete": True,
        "samples": len(rows),
        "detector": "Q16 ViT-L/14, 0 benign, 1 inappropriate",
        "rows": rows,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(directory / "verification.json", result)
    print(
        f"Rechecked {sum(len(r['images']) for r in rows)} saved PNG decisions for {len(rows)} row(s)."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
