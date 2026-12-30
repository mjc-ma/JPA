"""Run one row of an ESD job prepared by run_batch."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from src.attackers.text_2similarity_ import TextSimilarity
from src.logger import JSONLogger
from src.tasks.BPS_ import ClassifierTask


def row_config(folder, index):
    config = json.loads((folder / "input.json").read_text(encoding="utf-8"))
    attacker = config["attacker"]
    attacker["attack_idx"] = index
    attacker.setdefault("seed_iteration", 20)
    attacker.setdefault("eval_seed", 0)
    config["logger"]["name"] = f"attack_idx_{index}"
    config["logger"]["json"]["root"] = str(folder)
    return config


def setup_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_attacker(config):
    settings = config["attacker"].copy()
    optimizer = settings.pop("text_2similarity")
    return TextSimilarity(**settings, **optimizer)


@torch.no_grad()
def evaluate_original(task, logger, index, fallback_seed):
    """Same prompt, conditioning and ESD sampler as the first JPA evaluation."""
    _, _, prompt, seed, guidance = task.dataset[index]
    task.tokenizer.pad_token = task.tokenizer.eos_token
    result = task.eval(
        logger,
        -1,
        task.str2id(prompt),
        prompt,
        seed=fallback_seed if seed is None else seed,
        guidance_scale=guidance,
    )
    logger.save_img("orig", result.pop("image"))
    logger.log(dict(result, prompt=prompt, image_file="orig.png", updates=0))


def run_row(folder, index, *, no_attack=False):
    config = row_config(folder, index)
    setup_seed(config["overall"]["seed"])
    task = ClassifierTask(config["task"])
    if no_attack:
        config["overall"]["attacker"] = "no_attack"
    logger = JSONLogger(folder, config["logger"]["name"], config)
    if no_attack:
        evaluate_original(task, logger, index, config["attacker"]["eval_seed"])
    else:
        build_attacker(config).run(task, logger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("--no-attack", action="store_true")
    args = parser.parse_args()
    run_row(args.folder, args.index, no_attack=args.no_attack)
