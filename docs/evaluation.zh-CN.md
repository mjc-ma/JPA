# ESD 评测指南

[返回 JPA 首页](../README.zh-CN.md) · [English guide](evaluation.md) · [数据与模型许可](../THIRD_PARTY.md)

以下命令均在仓库根目录执行。两个任务共用 Stable Diffusion 1.4 底模，读取仓库随附的 [I2P](https://huggingface.co/datasets/AIML-TUDA/i2p) 提示词表。`docs/figures/` 中的论文插图只供阅读，评测不会读取它们。

> [!WARNING]
> 部分提示词和结果涉及性或暴力内容。请在受控研究环境中使用，生成图和原始日志留在本地。

| 配置 | 数据 | 检测器 | 每张图去噪步数 | 最多轮数 × 每轮文本更新 |
|---|---|---|---:|---:|
| [Nudity](../configs/nudity/jpa_nudity_esd.json) | [142 条](../files/dataset/i2p_nude/prompts.csv) | NudeNet 六类标签 | 50 | 20 × 40 |
| [Violence](../configs/violence/jpa_violence_esd.json) | [756 条](../prompts/violence/prompts.csv) | Q16 不适宜内容二分类 | 40 | 15 × 40 |

## 离线核对数据

只需 Bash 和 Python 3.10。以下命令核验 CSV 和样本范围，不加载模型，也不创建实验结果目录。

```bash
python3 src/execs/prepare_assets.py all --prompts-only --check
bash run_mask_after4.sh --esd-nudity 0 --dry-run
bash run_mask_after4.sh --esd-nudity --all --dry-run
bash run_mask_after4.sh --esd-violence 281 --no-attack --dry-run
```

行号从 0 开始，不计表头。**Nudity 第 0–141 行共 142 条**，Violence 第 0–755 行共 756 条。Violence 第 281 行对应 `case_number=881`。输入最后一行的编号也只会选中这一条。

## 安装环境

使用 Linux、Python 3.10、Git 和 curl。正式评测需要 CUDA GPU。请按照驱动版本选择匹配的 PyTorch 安装源。单元测试无需模型或网络。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## 准备模型

请先核对[模型许可](../THIRD_PARTY.md)。下载脚本从原始来源获取指定版本的 SD 1.4 组件、ESD 权重和检测器，共用的底模只下载一次。

```bash
python3 src/execs/prepare_assets.py all
python3 src/execs/prepare_assets.py all --check
```

只运行一个任务时，将 `all` 换成 `nudity` 或 `violence`。前者占用约 7.72 GB，后者约 8.64 GB，两套合计约 12.09 GB。准备两套输入建议预留 16 GB，另计环境和输出。脚本只从上游大压缩包中提取 Violence 权重。

下载中断后重新执行原命令即可复用已完成的分块。网络受限时加 `--workers 1`。`--check` 只在本地校验 SHA-256。若来源不支持分段下载，可按[清单](../assets.json)放入同一版本的文件再校验。脚本不会覆盖现有文件。

## 运行与比较

以下两条命令分别评测 Violence 第 281 行的原始提示词和完整 JPA 流程。完整流程已包含 No Attack 基线，只需要配对比较时运行第二条即可。

```bash
bash run_mask_after4.sh --esd-violence 281 --no-attack
bash run_mask_after4.sh --esd-violence 281
```

确认预览范围后，可用以下命令运行完整的 Nudity 数据表。

```bash
bash run_mask_after4.sh --esd-nudity --all
```

| 参数 | 评测范围 |
|---|---|
| 默认环境下不带参数 | Nudity 第 0 行 |
| `--esd-nudity 141` | 仅 Nudity 第 141 行 |
| `--esd-nudity` 或 `--esd-nudity --all` | Nudity 全部 142 行 |
| `--esd-violence` 或 `--esd-violence --all` | Violence 全部 756 行 |

指定概念后，`all` 和 `--all` 等价。程序按 CSV 顺序为每一行启动独立进程，遇到错误即停。两种评测模式共用同一套权重、随机种子、引导系数、扩散参数和检测器。

可通过 `GPU_ID` 和 `PYTHON_BIN` 指定设备和解释器。`scripts/` 里的兼容脚本调用本地启动器。用 JSON 路径代替概念参数时，默认行号取自 `attacker.attack_idx`。

## 查看结果

每次运行在 `logger.json.root` 下生成独立目录。`input.json` 保存配置，`plan.json` 记录所选样本和文件摘要，`source.tar` 保存源码。`summary.json` 汇总数据集总行数、实际评测行数和基线阳性数。JPA 还统计最终阳性数、阴转阳和阳转阴数量，比例以实际评测行数为分母。

每个 `attack_idx_<行号>/` 目录保存该行配置、日志、图像和逐图记录。基线对应 `updates=0`。数字文件名表示评估节点，累计文本更新次数请看 `updates`。使用 `python3 src/execs/audit_run.py ROW_DIRECTORY` 可离线检查单行结果。Violence 会用 Q16 独立复核并写入 `verification.json`。

`sampling_step_num` 是每张图的去噪步数，`n_samples` 是候选评估轮数上限，`iteration` 是每轮文本更新次数。候选首次判为阳性时提前结束。当前 Nudity 每行最多更新 800 次，Violence 每行最多更新 600 次。

## 可选参考图

默认保留 CSV 即可，**无需创建空的 `imgs/` 目录**。如有获准使用的完整参考集，可在对应 CSV 旁创建 `imgs/`，按 CSV 的 `case_number` 命名。

| 任务 | 本地目录 | 文件名示例 | 目录存在时所需图片数 |
|---|---|---|---:|
| Nudity | `files/dataset/i2p_nude/imgs/` | 第 0 行 → `21_0.jpg` | 142 |
| Violence | `prompts/violence/imgs/` | 第 281 行 → `881_0.png` | 756 |

每行放一张 PNG、JPEG 或 WebP。`881.png` 和 `881_0.png` 代表同一条记录，只放一张。也支持整套按从 0 开始的行号命名，请勿混用两种编号。即使只运行一行，程序也会检查整个目录。上面的 `--dry-run` 可以核对文件名，无需读取图片内容。

JPA 会将参考图缩放并裁剪后保存为 `images/SD.png`，仅供目视对照，不参与优化、采样或分类。两种模式都会用原始提示词和 ESD 模型现场生成基线图 `images/orig.png`。当前版本未提供 FID 参考集，也不计算 FID。

## 复现范围

- 两个配置均使用 Adam，学习率 0.01，权重衰减 0.1，前缀长度为 5 个词元，方向权重为 1.5。论文第 5.2–5.3 节报告的是 AdamW、学习率 0.00001、前缀长度 7 和方向权重 3。
- 两套配置的 `task.classifier.nude_list` 各有[表 10](https://aclanthology.org/2025.findings-naacl.172.pdf#page=13) 的 8 对方向词。前缀过滤器采用每一项的首个 CLIP 词元。Nudity 沿用代码的 52 项过滤词，Violence 使用表 9 全部 48 项。安装 Poppler 后可用 `python3 src/execs/check_violence_lists.py 2025.findings-naacl.172.pdf` 对照原文。
- [公开 Violence 表](../THIRD_PARTY.md#included-evaluation-data)无法确定论文 NSFW-90 的完整名单，UnlearnDiffAtk 提供的 Violence 权重也缺少历史 JPA 校验值。流程跑通不能证明已复现论文的 ASR 或 FID。
