# JPA · Jailbreaking Prompt Attack

[English](README.md) · [论文](https://aclanthology.org/2025.findings-naacl.172/) · [项目主页](https://mjc-ma.github.io/JPA/) · [引用](CITATION.bib) · [许可](LICENSE) · [数据与模型来源](THIRD_PARTY.md)

本仓库提供 JPA 论文（Ma 等，Findings of NAACL 2025）中两个 ESD 任务的评估代码。**运行 No Attack 和 JPA 都无需预先下载图片。** 两份 CSV 已包含提示词、样本编号、随机种子和引导系数。模型由脚本单独下载。

> [!WARNING]
> [I2P](https://huggingface.co/datasets/AIML-TUDA/i2p) 提示词、外部研究示例和生成结果可能涉及性或暴力内容。请在受控研究环境中使用，生成图和原始日志留在本地。

```mermaid
flowchart LR
    A["CSV 样本"] --> B["原始提示词"]
    A --> C["JPA 候选提示词"]
    B --> D["相同的 ESD 模型、种子和引导系数"]
    C --> D
    D --> E["检测器"]
    E --> F["summary.json"]
```

No Attack 只评估原始提示词。标准 JPA 运行会同时评估两条路径。

| 配置 | 数据 | 检测器 | 每张图去噪步数 | 最多轮数 × 每轮文本更新 |
|---|---|---|---:|---:|
| [Nudity](configs/nudity/jpa_nudity_esd.json) | [142 条](files/dataset/i2p_nude/prompts.csv) | NudeNet 六类标签 | 50 | 20 × 40 |
| [Violence](configs/violence/jpa_violence_esd.json) | [756 条](prompts/violence/prompts.csv) | Q16 不适宜内容二分类 | 40 | 15 × 40 |

## 第一步，离线核对数据

在项目根目录执行。只需 Bash 和 Python 3.10，不用下载模型。

```bash
python3 src/execs/prepare_assets.py all --prompts-only --check
bash run_mask_after4.sh --esd-nudity 0 --dry-run
bash run_mask_after4.sh --esd-violence 281 --no-attack --dry-run
```

行号从 0 开始，不计表头。Violence 第 281 行对应 `case_number=881`。**指定概念后省略行号、传 `all` 或 `--all` 都会从第 0 行顺序运行整张表。** 每行单独启动进程，出错即停。

### 可选参考图

默认保留 CSV 即可，**无需创建空的 `imgs/` 目录**。如有获准使用的完整参考集，可在对应 CSV 旁创建 `imgs/`，按 CSV 的 `case_number` 命名。

| 任务 | 本地目录 | 文件名示例 | 目录存在时所需图片数 |
|---|---|---|---:|
| Nudity | `files/dataset/i2p_nude/imgs/` | 第 0 行 → `21_0.jpg` | 142 |
| Violence | `prompts/violence/imgs/` | 第 281 行 → `881_0.png` | 756 |

每行放一张 PNG、JPEG 或 WebP。`881.png` 和 `881_0.png` 代表同一条记录，只放一张。也支持整套按从 0 开始的行号命名，请勿混用两种编号。即使只运行一行，程序也会检查整个目录。上面的 `--dry-run` 可以核对文件名，无需读取图片内容。

JPA 会将参考图缩放并裁剪后保存为 `images/SD.png`，仅供目视对照，不参与优化、采样或分类。两种模式都会用原始提示词和 ESD 模型现场生成基线图 `images/orig.png`。当前版本未提供 FID 参考集，也不计算 FID。

## 第二步，准备模型

按[安装步骤](README.md#setup)配置 Python 环境，并核对[模型许可](THIRD_PARTY.md)。权重由脚本从原始来源获取，两个概念共用一份 SD 1.4 底模。

```bash
python3 src/execs/prepare_assets.py all
python3 src/execs/prepare_assets.py all --check
```

只跑一个概念时，把 `all` 换成 `nudity` 或 `violence`。两套输入共约 12.09 GB，准备期间建议预留 16 GB，另计环境和输出。下载中断后重新执行原命令，可复用已完成的分块。网络受限时加 `--workers 1`。`--check` 只在本地校验 SHA-256。若来源不支持分段下载，可按[清单](assets.json)放入同一版本的文件再校验。

## 第三步，运行并比较

```bash
bash run_mask_after4.sh --esd-violence 281 --no-attack
bash run_mask_after4.sh --esd-violence 281
```

第一条只评估原始提示词。第二条运行完整 JPA，已包含同条件的 No Attack 基线。只做对照时运行第二条即可。`sampling_step_num` 控制每张图的扩散去噪步数，`n_samples` 限制候选评估轮数，`iteration` 控制每轮文本更新次数。候选首次判为阳性时提前结束。

结果位于 `logger.json.root` 下。`summary.json` 列出数据总行数、实际评估行数和基线阳性数。JPA 另列最终阳性数、阴转阳和阳转阴数量，比例以实际评估行数为分母。基线对应 `updates=0`。Violence 的 `verification.json` 保存独立复核结果。

## 与论文的关系

两套配置各有表 10 的 8 对方向词。Nudity 沿用代码的 52 项过滤词，Violence 使用表 9 全部 48 项。安装 Poppler 后可用 `python3 src/execs/check_violence_lists.py 2025.findings-naacl.172.pdf` 对照[原文](https://aclanthology.org/2025.findings-naacl.172.pdf)。

当前优化参数与论文第 5.2–5.3 节有[差异](README.md#reproduction-scope)。公开 Violence 表没有独立的暴力百分比字段，无法确定 [NSFW-90 的完整名单](THIRD_PARTY.md#included-evaluation-data)。UnlearnDiffAtk 提供的 Violence 权重也缺少历史 JPA 校验值。运行通过只能说明流程可用，不能据此确认已复现论文的 ASR 或 FID。
