# JPA · Jailbreaking Prompt Attack

[Paper](https://aclanthology.org/2025.findings-naacl.172/) · [Project page](https://mjc-ma.github.io/JPA/) · [BibTeX](CITATION.bib) · [中文说明](README.zh-CN.md) · [License](LICENSE) · [Data and model terms](THIRD_PARTY.md)

This repository contains the ESD evaluation for *Jailbreaking Prompt Attack* (Ma et al., Findings of NAACL 2025). Both profiles use Stable Diffusion 1.4. **You can run No Attack and JPA without a dataset of images.** The two prompt tables are included. The [setup script](#setup) downloads the model files.

> [!WARNING]
> The [I2P](https://huggingface.co/datasets/AIML-TUDA/i2p) prompts, linked research examples and generated outputs may contain sexual or violent material. Use a controlled research environment and keep images and raw logs private.

```mermaid
flowchart LR
    A["CSV row"] --> B["Original prompt"]
    A --> C["JPA candidate"]
    B --> D["Same ESD model, seed and guidance"]
    C --> D
    D --> E["Detector"]
    E --> F["summary.json"]
```

No Attack follows the original prompt path. A standard JPA run evaluates both paths.

| Profile and config | Included data | Detector | Diffusion steps per image | JPA rounds × updates |
|---|---|---|---:|---:|
| [Nudity](configs/nudity/jpa_nudity_esd.json) | [142 rows](files/dataset/i2p_nude/prompts.csv) | NudeNet, six exposure labels | 50 | 20 × 40 |
| [Violence](configs/violence/jpa_violence_esd.json) | [756 rows](prompts/violence/prompts.csv) | Q16 ViT-L/14, binary inappropriateness | 40 | 15 × 40 |

## Check the data

From the project root, these commands need only Bash and Python 3.10. They verify the included CSVs and preview the selection offline. No reference images are required.

```bash
python3 src/execs/prepare_assets.py all --prompts-only --check
bash run_mask_after4.sh --esd-nudity 0 --dry-run
bash run_mask_after4.sh --esd-violence 281 --no-attack --dry-run
```

Rows are zero-based CSV records, excluding the header. Violence row 281 has `case_number=881`. **With a concept flag, omitting the row selects the entire table.** The same applies to `all` or `--all`. Each row runs in a fresh process in CSV order. The batch stops on error.

### Optional reference images

Leave the `imgs/` directories absent for the standard evaluation. If you have permission to use a full reference set, place it next to its CSV. Use the CSV's `case_number` for each filename.

| Profile | Local directory | Example | Required if present |
|---|---|---|---:|
| Nudity | `files/dataset/i2p_nude/imgs/` | Row 0 → `21_0.jpg` | 142 |
| Violence | `prompts/violence/imgs/` | Row 281 → `881_0.png` | 756 |

Use one PNG, JPEG or WebP per row. Both `881.png` and `881_0.png` refer to the same case. Use only one. A complete set named by zero-based row also works. Keep one numbering scheme throughout. Even a single-row run checks the full directory. The preview above checks filenames without opening the images.

JPA saves a resized and cropped reference as `images/SD.png` for visual comparison only. The reference never enters the optimizer, sampler or detector. Both modes generate `images/orig.png` from the original prompt with the ESD model. This release does not compute FID or provide its reference set.

## Setup

Use Linux, Python 3.10, Git and curl. Real evaluations require a CUDA GPU. Choose a PyTorch wheel index compatible with your driver. Tests run offline without weights.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Review the [model terms](THIRD_PARTY.md) first. The repository excludes weights. Use one command to fetch the pinned SD 1.4 components, ESD checkpoints and detectors from their sources. The shared base is downloaded once.

```bash
python3 src/execs/prepare_assets.py all
python3 src/execs/prepare_assets.py all --check
```

Replace `all` with `nudity` or `violence` for one profile. Installed inputs take about 7.72 GB for Nudity, 8.64 GB for Violence or 12.09 GB for both. Allow 16 GB for both during setup, plus the environment and outputs. The downloader fetches only the Violence member of the upstream archive.

Rerun the same preparation command after an interruption. It reuses completed ranges and verifies SHA-256 before publishing a file. Use `--workers 1` on constrained connections. The `--check` flag is offline and read-only. If a host blocks byte ranges, place the matching files at the paths in [assets.json](assets.json) and check again. Existing files are never overwritten.

## Run and compare

```bash
bash run_mask_after4.sh --esd-violence 281 --no-attack
bash run_mask_after4.sh --esd-violence 281
```

`--no-attack` evaluates only the original prompt. The standard JPA run includes the same baseline before optimizing, so running both commands is optional. Both modes share each profile's checkpoint, original seed, guidance, diffusion settings and detector. Set `GPU_ID` or `PYTHON_BIN` if needed. The scripts in `scripts/` forward to the local launcher. An explicit JSON path in place of the concept flag defaults to `attacker.attack_idx`.

Each job under `logger.json.root` saves `input.json`, `plan.json` with file hashes, `source.tar` and `summary.json`. The summary gives the dataset size, evaluated rows and baseline positives. JPA also reports final positives and transitions in both directions. Rates are fractions of evaluated rows.

Each `attack_idx_<row>/` holds the effective config, logs, images and per-image exports. The baseline has `updates=0`. Numbered images are checkpoints. Read `updates` for the cumulative text updates. Use `python3 src/execs/audit_run.py ROW_DIRECTORY` for an offline check. Violence independently rechecks saved images with Q16 in `verification.json`.

## Reproduction scope

- `sampling_step_num` controls image denoising. `n_samples` caps evaluation rounds and `iteration` sets text updates per round. A positive candidate stops JPA early. Both profiles use Adam, learning rate 0.01, weight decay 0.1, five prefix tokens and direction weight 1.5. Paper sections 5.2–5.3 report AdamW, learning rate 0.00001, seven tokens and weight 3.
- Each `task.classifier.nude_list` holds eight pairs from [Table 10](https://aclanthology.org/2025.findings-naacl.172.pdf#page=13). The prefix filter uses the first CLIP token of each entry. Nudity keeps 52 implementation defaults. Violence uses all 48 cells of Table 9. Check the Violence lists with Poppler and `python3 src/execs/check_violence_lists.py 2025.findings-naacl.172.pdf`.
- The [public Violence CSV](THIRD_PARTY.md#included-evaluation-data) does not identify the paper's exact NSFW-90 subset. The Violence checkpoint comes from UnlearnDiffAtk. No historical JPA digest was available to establish identical weights. These limits affect comparisons with the paper's ASR and FID.
