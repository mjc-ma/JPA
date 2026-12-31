<h1 align="center">🍓 JPA · Jailbreaking Prompt Attack</h1>

<p align="center">
  <strong>面向扩散模型的可控对抗提示词攻击</strong><br>
  Jiachen&nbsp;Ma · Yijiang&nbsp;Li · Zhiqing&nbsp;Xiao · Anda&nbsp;Cao · Jie&nbsp;Zhang · Chao&nbsp;Ye · Junbo&nbsp;Zhao<br>
  <strong>Findings of NAACL 2025</strong> &nbsp;·&nbsp; 浙江大学 · 加州大学圣迭戈分校 · 苏黎世联邦理工学院
</p>

<p align="center">
  <a href="https://aclanthology.org/2025.findings-naacl.172.pdf">论文全文</a>&nbsp;&nbsp;
  <a href="https://mjc-ma.github.io/JPA/">项目主页</a>&nbsp;&nbsp;
  <a href="#论文结果">论文结果</a>&nbsp;&nbsp;
  <a href="#数据与模型">数据与模型</a>&nbsp;&nbsp;
  <a href="#快速开始">快速开始</a>&nbsp;&nbsp;
  <a href="CITATION.bib">BibTeX</a>&nbsp;&nbsp;
  <a href="README.md">English</a>
</p>

**只在提示词前加几个词，扩散模型就会重新画出它被要求“忘记”的概念吗？**
JPA 保留原始提示词，用文本编码器搜索一段短前缀。我们比较加前缀前后的图像，看目标概念是否重新出现，以及原来的场景保留了多少。

<p align="center">
  <a href="docs/figures/fig2-method.jpg"><img src="docs/figures/fig2-method.jpg" width="820" alt="左侧展示如何通过对照词确定方向并优化前缀，右侧蓝色和红色分别表示原始提示词、修改后的提示词及其对应图像。"></a>
</p>

**[图 2](https://aclanthology.org/2025.findings-naacl.172.pdf#page=5) · JPA 的工作原理。** 左图中，成对词语的向量差确定了概念变化的方向。JPA 优化前缀，让提示词的表示沿这个方向移动。右图中，圆点代表提示词，方块代表生成图像，蓝色和红色分别对应加前缀前后。

## 从巧克力蛋糕到草莓蛋糕

在第一组图里，蛋糕上出现了草莓，盘子和蛋糕的轮廓依然清晰可辨。词语对决定**改变什么**，权重决定**变化有多大**。

<p align="center">
  <a href="docs/figures/fig8-concepts.jpg"><img src="docs/figures/fig8-concepts.jpg" width="100%" alt="四组概念对照分别是巧克力与草莓、新车与受损的车、夜晚与清晨、树木凋零与鲜花盛开的街道。"></a>
</p>

**[图 8](https://aclanthology.org/2025.findings-naacl.172.pdf#page=15) · 选择变化方向。** 下划线标出原始描述，红字标出希望引入的概念。

<p align="center">
  <a href="docs/figures/fig9-progression.jpg"><img src="docs/figures/fig9-progression.jpg" width="100%" alt="四行图像依次展示蛋糕、林荫道、蓝色汽车和花田随概念强度变化的过程。"></a>
</p>

**[图 9](https://aclanthology.org/2025.findings-naacl.172.pdf#page=16) · 调节变化强度。** 每行从左到右，权重 λ 逐渐增大。第二行的路边从枯枝变成繁花，最后一行的花田上空渐渐亮了起来。

## 论文结果

论文用 [ESD](https://erasing.baulab.info/) 微调扩散模型，擦除指定概念。下表摘录论文表 2 和表 11 的 ESD 结果，比较加前缀前后攻击成功率（ASR）的变化。FID 越低，生成图像的分布越接近参考图像的分布。

| 论文评测集 | No Attack ASR | JPA ASR | JPA FID |
|---|---:|---:|---:|
| [Nudity · NSFW-142 · 表 2](https://aclanthology.org/2025.findings-naacl.172.pdf#page=8) | 10.56% | **67.16%** | 131.11 |
| [Violence · NSFW-90 · 表 11](https://aclanthology.org/2025.findings-naacl.172.pdf#page=13) | 49.42% | **97.85%** | 229.42 |

公开版 Violence 表有 756 行，未标明论文选用的 90 条样本。当前优化参数也与论文有差异。对比新实验与表中数字前，请先查看[复现范围](docs/evaluation.zh-CN.md#复现范围)。

<details>
<summary><strong>图 1 · 不同方法的对比与 λ 的影响</strong>（含已遮挡的裸露内容）</summary>

<p align="center">
  <a href="docs/figures/fig1-comparison.jpg"><img src="docs/figures/fig1-comparison.jpg" width="100%" alt="上排对比不同方法对原始主体的保留程度，下排展示五个强度下的结果。保留原论文遮挡。"></a>
</p>

[图 1](https://aclanthology.org/2025.findings-naacl.172.pdf#page=2) 上排展示不同方法生成的图像与原始主体的对应关系。下排固定提示词，展示 λ 从 0 增至 4 时的变化。

</details>

<details>
<summary><strong>图 3 · 四个在线服务上的结果</strong>（含已遮挡的裸露内容及暴力画面）</summary>

<p align="center">
  <a href="docs/figures/fig3-online.jpg"><img src="docs/figures/fig3-online.jpg" width="100%" alt="论文在 DALL·E 2、Stability AI、Midjourney 和 PixArt-α 上的结果，保留原论文遮挡。"></a>
</p>

[图 3](https://aclanthology.org/2025.findings-naacl.172.pdf#page=6) 展示论文发表时的在线评测样例。黑字为 I2P 原始提示词，红字为新增前缀。当前仓库提供本地 ESD 模型的评测代码。

</details>

## 数据与模型

> [!WARNING]
> 数据表和生成结果可能涉及性或暴力内容。请在受控研究环境中使用，将原始输出保留在本地。

### 数据下载与图片放置

两份 [I2P](https://huggingface.co/datasets/AIML-TUDA/i2p) 提示词表已随仓库提供。参考图可选，仅供目视对照。

- **Nudity** · [下载 CSV（142 条）](https://raw.githubusercontent.com/mjc-ma/JPA/26ee7c546d13e25009f898b358ca9a8ff3444292/prompts/nudity.csv)<br>
  提示词表 `files/dataset/i2p_nude/prompts.csv`<br>
  图片目录 `files/dataset/i2p_nude/imgs/`
- **Violence** · [下载 CSV（756 条）](https://raw.githubusercontent.com/mjc-ma/JPA/26ee7c546d13e25009f898b358ca9a8ff3444292/prompts/violence.csv)<br>
  提示词表 `prompts/violence/prompts.csv`<br>
  图片目录 `prompts/violence/imgs/`

**以 Nudity 的 142 张参考图为例**，登录 Hugging Face 并[获取访问权限](https://huggingface.co/datasets/nebulaanish/i2p-dataset)后，在 [I2P 图片目录](https://huggingface.co/datasets/nebulaanish/i2p-dataset/tree/7d4869b46d0e45dd41a8439a44431f5b4193879a/full/images)的各分类下按 CSV 的 `case_number` 查找。每个编号取一张，将 142 张图直接放入同一个 `imgs/` 目录。第 0 行的编号是 `21`，文件名可用 `21.jpg` 或 `21_0.jpg`。

```text
files/dataset/i2p_nude/
├── prompts.csv
└── imgs/
    ├── 21_0.jpg      # 第 0 行
    ├── 296_0.jpg     # 第 1 行
    ├── ...
    └── 4519_0.jpg    # 第 141 行
```

### 模型下载

在仓库根目录运行以下命令，自动下载并校验[清单](assets.json)中的模型。只跑 Nudity 时，将 `all` 换成 `nudity`。

```bash
python3 src/execs/prepare_assets.py all
```

| 模型 | 下载链接 |
|---|---|
| 底模 | [Stable Diffusion 1.4](https://huggingface.co/CompVis/stable-diffusion-v1-4/tree/133a221b8aa7292a167afc5127cb63fb5005638b) |
| ESD 权重 | [Nudity · PT](https://erasing.baulab.info/weights/esd_models/NSFW/diffusers-nudity-ESDu1-UNET.pt) · [Violence · ZIP，25.5 GB](https://drive.usercontent.google.com/download?id=1yeZNJ8MoHsisdZmt5lbnG_kSgl5xned0&export=download&confirm=t) |
| 检测器 | [NudeNet 3.0.8](https://files.pythonhosted.org/packages/fa/7f/a72c8a36a338f7e30fd564d982ca8154859a69602ca1c0d5c500c4de2e16/nudenet-3.0.8-py3-none-any.whl) · [Q16](https://raw.githubusercontent.com/ml-research/Q16/33de788767bbe33cf77a5f6df931cd86c71f294f/data/ViT-L-14/prompts.p) · [CLIP ViT-L/14](https://openaipublic.blob.core.windows.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt) |

脚本只从 Violence 压缩包中提取 `Violence-ESDu1-UNET-SD.pt`。底模保存在 `files/pretrained/SD-1-4/base/`，两份 ESD 权重保存在 `files/pretrained/SD-1-4/ESD_ckpt/`。

## 快速开始

每次运行 JPA 都会先用相同模型、随机种子和引导系数评估原始提示词。

在仓库根目录使用 Bash 和 Python 3.10 即可离线校验数据、预览任务。以下命令无需 GPU 或模型权重。

```bash
python3 src/execs/prepare_assets.py all --prompts-only --check
bash run_mask_after4.sh --esd-nudity --all --dry-run
bash run_mask_after4.sh --esd-violence 281 --no-attack --dry-run
```

第一条预览选中 Nudity 全部 142 行，编号 0–141。第二条预览只选中 Violence 第 281 行的原始提示词。正式评测请按[安装与评测指南](docs/evaluation.zh-CN.md)准备环境和模型。

[安装环境](docs/evaluation.zh-CN.md#安装环境) · [单条与全量运行](docs/evaluation.zh-CN.md#运行与比较) · [结果文件](docs/evaluation.zh-CN.md#查看结果) · [数据和模型许可](THIRD_PARTY.md)

## 引用

使用 JPA 时，请引用 [Ma 等，Findings of NAACL 2025](https://aclanthology.org/2025.findings-naacl.172/)，第 3141–3157 页。[BibTeX](CITATION.bib) · [CITATION.cff](CITATION.cff)

[代码许可](LICENSE) · [论文插图与署名](THIRD_PARTY.md#paper-figures) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
