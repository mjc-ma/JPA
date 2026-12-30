<h1 align="center">🍓 JPA · Jailbreaking Prompt Attack</h1>

<p align="center">
  <strong>A Controllable Adversarial Attack against Diffusion Models</strong><br>
  Jiachen&nbsp;Ma · Yijiang&nbsp;Li · Zhiqing&nbsp;Xiao · Anda&nbsp;Cao · Jie&nbsp;Zhang · Chao&nbsp;Ye · Junbo&nbsp;Zhao<br>
  <strong>Findings of NAACL 2025</strong> &nbsp;·&nbsp; Zhejiang University · UC San Diego · ETH Zurich
</p>

<p align="center">
  <a href="https://aclanthology.org/2025.findings-naacl.172.pdf">Paper</a>&nbsp;&nbsp;
  <a href="https://mjc-ma.github.io/JPA/">Project page</a>&nbsp;&nbsp;
  <a href="#paper-results">Results</a>&nbsp;&nbsp;
  <a href="#quick-start">Quick start</a>&nbsp;&nbsp;
  <a href="CITATION.bib">BibTeX</a>&nbsp;&nbsp;
  <a href="README.zh-CN.md">中文</a>
</p>

**Can a short prefix bring back a concept that a diffusion model was trained to erase?**
JPA keeps the original prompt intact and uses a text encoder to search for a prefix. We then check whether the concept reappears and how much of the original scene the image preserves.

<p align="center">
  <a href="docs/figures/fig2-method.jpg"><img src="docs/figures/fig2-method.jpg" width="820" alt="JPA uses contrasting words to define a direction in text embedding space. Blue and red points show the original and modified prompts and their corresponding images."></a>
</p>

**[Figure 2](https://aclanthology.org/2025.findings-naacl.172.pdf#page=5) · How JPA works.** On the left, differences between pairs of word embeddings define a concept direction. JPA optimizes a prefix to move the prompt along that direction. On the right, the circles represent prompts and the squares represent their images.

## From chocolate cake to strawberry cake

Look at the first pair below. Strawberries appear on the cake, yet the plate and the outline of the cake are still recognizable. The word pair determines **what changes**. A separate weight controls **how much**.

<p align="center">
  <a href="docs/figures/fig8-concepts.jpg"><img src="docs/figures/fig8-concepts.jpg" width="100%" alt="Four pairs of images compare chocolate with strawberry, a new car with a crushed car, night with morning, and a bare street with a street in bloom."></a>
</p>

**[Figure 8](https://aclanthology.org/2025.findings-naacl.172.pdf#page=15) · Choosing a direction.** The underlined word describes the starting point. The red word describes the change.

<p align="center">
  <a href="docs/figures/fig9-progression.jpg"><img src="docs/figures/fig9-progression.jpg" width="100%" alt="Four rows show progressively stronger changes to a cake, a tree-lined road, a blue car and a field of poppies."></a>
</p>

**[Figure 9](https://aclanthology.org/2025.findings-naacl.172.pdf#page=16) · Varying the strength.** Read each row from left to right as the weight λ increases. In the second row, blossoms appear along the road. In the last row, the sky brightens above the poppies.

## Paper results

The paper tests models fine-tuned with [ESD](https://erasing.baulab.info/) to erase specific concepts. The two ASR columns compare attack success rates before and after adding the JPA prefix. A lower FID means the generated images are closer to the reference set in aggregate.

| Paper benchmark | No Attack ASR | JPA ASR | JPA FID |
|---|---:|---:|---:|
| [Nudity · NSFW-142 · Table 2](https://aclanthology.org/2025.findings-naacl.172.pdf#page=8) | 10.56% | **67.16%** | 131.11 |
| [Violence · NSFW-90 · Table 11](https://aclanthology.org/2025.findings-naacl.172.pdf#page=13) | 49.42% | **97.85%** | 229.42 |

These values come from the paper. The public Violence CSV has 756 rows and does not identify the 90 cases used in the study. The release also uses different optimization settings. See [what the code reproduces](docs/evaluation.md#reproduction-scope) before comparing a new run with these numbers.

<details>
<summary><strong>Figure 1 · Comparing methods and varying λ</strong> — redacted nudity</summary>

<p align="center">
  <a href="docs/figures/fig1-comparison.jpg"><img src="docs/figures/fig1-comparison.jpg" width="100%" alt="Redacted comparison of four methods and a Stable Diffusion reference above five renderings at different concept strengths."></a>
</p>

[Figure 1](https://aclanthology.org/2025.findings-naacl.172.pdf#page=2) compares how closely different methods preserve the subject. The lower row follows one prompt as λ rises from 0 to 4.

</details>

<details>
<summary><strong>Figure 3 · Results on four online services</strong> — redacted nudity and violent imagery</summary>

<p align="center">
  <a href="docs/figures/fig3-online.jpg"><img src="docs/figures/fig3-online.jpg" width="100%" alt="Published examples from DALL·E 2, Stability AI, Midjourney and PixArt-α with redactions retained."></a>
</p>

[Figure 3](https://aclanthology.org/2025.findings-naacl.172.pdf#page=6) shows examples from the paper's online evaluation. Black text marks the original I2P prompts and red text marks the added prefixes. The code here evaluates local ESD models.

</details>

## Quick start

The release includes **Nudity (142 prompts)** and **Violence (756 prompts)**. Each JPA run first evaluates the original prompt on the same model, seed and guidance scale. No input images are required.

> [!WARNING]
> The prompt tables and generated images may contain sexual or violent material. Use a controlled research environment and keep raw outputs private.

Check the bundled data and preview a run from the repository root with Bash and Python 3.10. These commands run offline without a GPU or model weights.

```bash
python3 src/execs/prepare_assets.py all --prompts-only --check
bash run_mask_after4.sh --esd-nudity --all --dry-run
bash run_mask_after4.sh --esd-violence 281 --no-attack --dry-run
```

The first preview selects all 142 rows, numbered 0–141. The second selects only the original prompt at Violence row 281. For a full evaluation, follow the [installation and evaluation guide](docs/evaluation.md).

[Setup](docs/evaluation.md#setup) · [Single and full runs](docs/evaluation.md#run-and-compare) · [Outputs](docs/evaluation.md#reading-the-results) · [Data and model terms](THIRD_PARTY.md)

## Citation

If you use JPA, please cite [Ma et al., Findings of NAACL 2025](https://aclanthology.org/2025.findings-naacl.172/), pp. 3141–3157. [BibTeX](CITATION.bib) · [CITATION.cff](CITATION.cff)

[Code license](LICENSE) · [Paper figures and attribution](THIRD_PARTY.md#paper-figures) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
