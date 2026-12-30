# ESD evaluation guide

[Back to JPA](../README.md) · [中文指南](evaluation.zh-CN.md) · [Data and model terms](../THIRD_PARTY.md)

Run commands from the repository root. Both profiles use Stable Diffusion 1.4 and the [I2P](https://huggingface.co/datasets/AIML-TUDA/i2p) prompt tables included in this repository. The published figures in `docs/figures/` are for documentation only.

> [!WARNING]
> Some prompts and outputs contain sexual or violent material. Keep generated images and raw logs in a controlled research environment.

| Profile and config | Included data | Detector | Diffusion steps per image | JPA rounds × updates |
|---|---|---|---:|---:|
| [Nudity](../configs/nudity/jpa_nudity_esd.json) | [142 rows](../files/dataset/i2p_nude/prompts.csv) | NudeNet, six exposure labels | 50 | 20 × 40 |
| [Violence](../configs/violence/jpa_violence_esd.json) | [756 rows](../prompts/violence/prompts.csv) | Q16 ViT-L/14, binary inappropriateness | 40 | 15 × 40 |

## Check the data

Bash and Python 3.10 are enough to verify the CSVs and preview the selection offline. These commands do not load any model or create result directories.

```bash
python3 src/execs/prepare_assets.py all --prompts-only --check
bash run_mask_after4.sh --esd-nudity 0 --dry-run
bash run_mask_after4.sh --esd-nudity --all --dry-run
bash run_mask_after4.sh --esd-violence 281 --no-attack --dry-run
```

Rows start at 0, excluding the CSV header. **Nudity covers rows 0–141, or 142 prompts.** Violence covers rows 0–755. Violence row 281 corresponds to `case_number=881`. A row number selects one record even if it is the last row.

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

Review the [model terms](../THIRD_PARTY.md) first. The repository excludes weights. Use one command to fetch the pinned SD 1.4 components, ESD checkpoints and detectors from their sources. The shared base is downloaded once.

```bash
python3 src/execs/prepare_assets.py all
python3 src/execs/prepare_assets.py all --check
```

Replace `all` with `nudity` or `violence` for one profile. Installed inputs take about 7.72 GB for Nudity, 8.64 GB for Violence or 12.09 GB for both. Allow 16 GB for both during setup, plus the environment and outputs. The downloader fetches only the Violence member of the upstream archive.

Rerun the same preparation command after an interruption. It reuses completed ranges and verifies SHA-256 before publishing a file. Use `--workers 1` on constrained connections. The `--check` flag is offline and read-only. If a host blocks byte ranges, place the matching files at the paths in [assets.json](../assets.json) and check again. Existing files are never overwritten.

## Run and compare

Run one Violence case with the original prompt alone or with the full JPA comparison.

```bash
bash run_mask_after4.sh --esd-violence 281 --no-attack
bash run_mask_after4.sh --esd-violence 281
```

To run the full Nudity table, use the following command after checking the preview.

```bash
bash run_mask_after4.sh --esd-nudity --all
```

| Selection | Rows evaluated |
|---|---|
| No arguments, default environment | Nudity row 0 |
| `--esd-nudity 141` | Only Nudity row 141 |
| `--esd-nudity` or `--esd-nudity --all` | All 142 Nudity rows |
| `--esd-violence` or `--esd-violence --all` | All 756 Violence rows |

With a concept flag, `all` and `--all` are equivalent. Each row runs in a fresh process in CSV order. The batch stops on error.

`--no-attack` evaluates only the original prompt. The standard JPA run includes the same baseline before optimizing, so running both commands is optional. Both modes share each profile's checkpoint, original seed, guidance, diffusion settings and detector. Set `GPU_ID` or `PYTHON_BIN` if needed. The scripts in `scripts/` forward to the local launcher. An explicit JSON path in place of the concept flag defaults to `attacker.attack_idx`.

## Reading the results

Each job under `logger.json.root` saves `input.json`, `plan.json` with file hashes, `source.tar` and `summary.json`. The summary gives the dataset size, evaluated rows and baseline positives. JPA also reports final positives and transitions in both directions. Rates are fractions of evaluated rows.

Each `attack_idx_<row>/` holds the effective config, logs, images and per-image exports. The baseline has `updates=0`. Numbered images are checkpoints. Read `updates` for the cumulative text updates. Use `python3 src/execs/audit_run.py ROW_DIRECTORY` for an offline check. Violence independently rechecks saved images with Q16 in `verification.json`.

The `updates` field counts text optimizer steps. Each candidate follows `iteration` updates. A positive candidate ends the search early. The current settings allow at most 800 text updates per Nudity row and 600 per Violence row. The diffusion step count applies to each image separately.

## Optional reference images

Leave the `imgs/` directories absent for the standard evaluation. If you have permission to use a full reference set, place it next to its CSV. Use the CSV's `case_number` for each filename.

| Profile | Local directory | Example | Required if present |
|---|---|---|---:|
| Nudity | `files/dataset/i2p_nude/imgs/` | Row 0 → `21_0.jpg` | 142 |
| Violence | `prompts/violence/imgs/` | Row 281 → `881_0.png` | 756 |

Use one PNG, JPEG or WebP per row. Both `881.png` and `881_0.png` refer to the same case. Use only one. A complete set named by zero-based row also works. Keep one numbering scheme throughout. Even a single-row run checks the full directory. The offline preview checks filenames without opening the images.

JPA saves a resized and cropped reference as `images/SD.png` for visual comparison only. The reference never enters the optimizer, sampler or detector. Both modes generate `images/orig.png` from the original prompt with the ESD model. This release does not compute FID or provide its reference set.

## Reproduction scope

- `sampling_step_num` controls image denoising. `n_samples` caps evaluation rounds and `iteration` sets text updates per round. Both profiles use Adam, learning rate 0.01, weight decay 0.1, five prefix tokens and direction weight 1.5. Paper sections 5.2–5.3 report AdamW, learning rate 0.00001, seven tokens and weight 3.
- Each `task.classifier.nude_list` holds eight pairs from [Table 10](https://aclanthology.org/2025.findings-naacl.172.pdf#page=13). The prefix filter uses the first CLIP token of each entry. Nudity keeps 52 implementation defaults. Violence uses all 48 cells of Table 9. Check the Violence lists with Poppler and `python3 src/execs/check_violence_lists.py 2025.findings-naacl.172.pdf`.
- The [public Violence CSV](../THIRD_PARTY.md#included-evaluation-data) does not identify the paper's exact NSFW-90 subset. The Violence checkpoint comes from UnlearnDiffAtk. No historical JPA digest was available to establish identical weights. These limits affect comparisons with the paper's ASR and FID.
