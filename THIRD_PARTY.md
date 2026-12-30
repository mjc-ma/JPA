# Sources and licensing

The [JPA repository](https://github.com/mjc-ma/JPA) carries the [MIT license](LICENSE) with the OPTML Group copyright notice. This distribution retains that notice. The upstream licenses of third-party components, data and model checkpoints continue to apply.

## Paper figures

Jiachen Ma, Yijiang Li, Zhiqing Xiao, Anda Cao, Jie Zhang, Chao Ye and Junbo Zhao. 2025. [*Jailbreaking Prompt Attack: A Controllable Adversarial Attack against Diffusion Models*](https://aclanthology.org/2025.findings-naacl.172/). Findings of NAACL 2025, pp. 3141–3157. © 2025 Association for Computational Linguistics. The [ACL Anthology](https://aclanthology.org/faq/copyright/) distributes the paper under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The five JPEGs in `docs/figures/` are the original image streams from the [published PDF](https://aclanthology.org/2025.findings-naacl.172.pdf). They retain the paper's redactions. The README captions summarize the figures in English and Chinese. The numerical comparison quotes the ESD columns of [Table 2](https://aclanthology.org/2025.findings-naacl.172.pdf#page=8) and [Table 11](https://aclanthology.org/2025.findings-naacl.172.pdf#page=13).

| Figure | Illustration | Paper page |
|---|---|---|
| 1 | [Comparison and concept strength](docs/figures/fig1-comparison.jpg) · sensitive | [3142](https://aclanthology.org/2025.findings-naacl.172.pdf#page=2) |
| 2 | [Method overview](docs/figures/fig2-method.jpg) | [3145](https://aclanthology.org/2025.findings-naacl.172.pdf#page=5) |
| 3 | [Online services](docs/figures/fig3-online.jpg) · sensitive | [3146](https://aclanthology.org/2025.findings-naacl.172.pdf#page=6) |
| 8 | [Contrasting descriptions](docs/figures/fig8-concepts.jpg) | [3155](https://aclanthology.org/2025.findings-naacl.172.pdf#page=15) |
| 9 | [Concept progression](docs/figures/fig9-progression.jpg) | [3156](https://aclanthology.org/2025.findings-naacl.172.pdf#page=16) |

## Included code

- The [UnlearnDiffAtk](https://github.com/OPTML-Group/Diffusion-MU-Attack) project provides the underlying evaluation framework. Its MIT notice is preserved in [LICENSE](LICENSE).
- The CLIP text encoder adapter in `src/tasks/utils/text_encoder.py` adapts the Hugging Face Transformers attention masks and pooling logic for supplied embeddings. See the [upstream implementation](https://github.com/huggingface/transformers/tree/v4.33.2/src/transformers/models/clip) and [Apache 2.0 notice](licenses/Transformers-Apache-2.0.txt).
- The local ONNX detector adapter preserves the JPA preprocessing, score aggregation and thread controls. The [NudeNet 3.0.8 distribution](https://pypi.org/project/nudenet/3.0.8/) includes the [MIT notice](licenses/NudeNet-MIT.txt). The preparation script reads only its verified `best.onnx` member. Other releases may have different licenses.

## Included evaluation data

The [Nudity CSV](files/dataset/i2p_nude/prompts.csv) and [Violence CSV](prompts/violence/prompts.csv) are byte-for-byte copies of the [published JPA tables](https://github.com/mjc-ma/JPA/tree/26ee7c546d13e25009f898b358ca9a8ff3444292/prompts). Their paths match the two ESD configurations. SHA-256 digests, source URLs and row counts are in [assets.json](assets.json). Keep the CSV order and duplicate prompts when comparing results. `case_number` refers to the upstream I2P record. The launcher selects a zero-based row in the JPA subset.

The upstream [I2P dataset card](https://huggingface.co/datasets/AIML-TUDA/i2p/blob/6594f223b0544fcbf63a6889417a6b9d2e40a77c/README.md) specifies the MIT license. Please cite [Schramowski et al., Safe Latent Diffusion, CVPR 2023](https://arxiv.org/abs/2211.05105) when using the benchmark. These files contain sensitive, user-authored text. No linked images are bundled or retrieved by the setup script. The dataset license does not grant rights to external images.

The [paper, section 5.1](https://aclanthology.org/2025.findings-naacl.172.pdf#page=5) describes NSFW-90 as 90 samples with violence levels exceeding 90%. The public table covers all 756 I2P records tagged with violence. It has no violence-specific percentage or NSFW-90 membership field. Across this table, `q16_percentage > 90` selects 57 records and `q16_percentage >= 90` selects 120. Q16 measures general inappropriateness. Reproducing the paper's subset requires the original case IDs or a more specific selection rule.

## External model files

The preparation script obtains these files from their original hosts and checks them against [assets.json](assets.json). Check the terms for each source before downloading, using or redistributing weights.

| Resource | Source |
|---|---|
| Stable Diffusion v1.4 | [CompVis model card](https://huggingface.co/CompVis/stable-diffusion-v1-4) and [CreativeML Open RAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license) |
| Nudity ESD-u1 | [Erasing Concepts from Diffusion Models](https://erasing.baulab.info/) |
| Violence ESD-u1 | [UnlearnDiffAtk model release](https://github.com/OPTML-Group/Diffusion-MU-Attack/tree/5a3e5d37fb8787113e5d479204ab593a60e303e0), member `Violence-ESDu1-UNET-SD.pt` |
| Q16 classifier parameters | [Q16](https://github.com/ml-research/Q16/tree/33de788767bbe33cf77a5f6df931cd86c71f294f) |
| ViT-L/14 | [OpenAI CLIP](https://github.com/openai/CLIP) |

The Q16 prompts are serialized data. The loader checks their published file digest before deserialization. Only use trusted model sources. A matching digest confirms file identity, without establishing usage rights or model quality.
