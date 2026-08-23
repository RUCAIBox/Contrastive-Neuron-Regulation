<div align="center">
  <img src="assets/cnr-hero-v2.png" width="100%" alt="Contrastive Neuron Regulation：稀疏、冻结主干的推理轨迹调控方法">

  <h1>用于思维链推理的对比神经元调控</h1>

  <p><strong>发现与推理展开相关的神经元，进行稀疏调控，同时保持模型主干冻结。</strong></p>

  <p>
    <img src="https://img.shields.io/badge/EMNLP%202026-%E4%B8%BB%E4%BC%9A%E8%AE%BA%E6%96%87-7C3AED?style=flat-square" alt="EMNLP 2026 主会论文">
    <a href="https://github.com/Blancacacher/Contrastive-Neuron-Regulation/actions/workflows/quality.yml"><img src="https://img.shields.io/github/actions/workflow/status/Blancacacher/Contrastive-Neuron-Regulation/quality.yml?branch=main&amp;style=flat-square&amp;label=quality" alt="质量检查"></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.10+">
    <img src="https://img.shields.io/badge/PyTorch-research-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/vLLM-eager%20hooks-6C63FF?style=flat-square" alt="vLLM eager hooks">
    <a href="CITATION.cff"><img src="https://img.shields.io/badge/citation-CFF-4C8CBF?style=flat-square" alt="引用信息"></a>
  </p>

  <p>
    <a href="#方法亮点">方法亮点</a> ·
    <a href="#主要结果">主要结果</a> ·
    <a href="#cnr-流程">CNR 流程</a> ·
    <a href="#作者">作者</a> ·
    <a href="#快速开始">快速开始</a> ·
    <a href="#论文配置复现">论文配置</a> ·
    <a href="#引用">引用</a>
  </p>

  <p><a href="README.md">English</a> | <strong>简体中文</strong></p>
</div>

---

本仓库是 **EMNLP 2026 主会论文** *Contrastive Neuron Regulation for Chain-of-Thought Reasoning* 的官方实现。CNR 通过构造正确性受控的“展开—简洁”推理轨迹对，识别与推理展开相关的 MLP 神经元，并在生成过程中仅抑制这些稀疏神经元。

> [!TIP]
> **本文已被 EMNLP 2026 主会录用。**

> [!NOTE]
> 本仓库包含完整核心流程：轨迹对构造、激活收集、神经元评分、固定系数干预、自适应系数学习与最终评测。

## 作者

<div align="center">
  <table>
    <tr>
      <td align="center" width="220">
        <a href="https://github.com/Blancacacher"><img src="assets/authors/zitao-su.jpg" width="150" alt="Zitao Su"></a><br>
        <strong>Zitao Su</strong><br>
        <sub>中国人民大学</sub><br>
        <sub><a href="https://github.com/Blancacacher">个人主页</a></sub>
      </td>
      <td align="center" width="220">
        <a href="https://txy77.github.io/homepage/"><img src="assets/authors/xinyu-tang.jpg" width="150" alt="Xinyu Tang"></a><br>
        <strong>Xinyu Tang</strong><br>
        <sub>中国人民大学</sub><br>
        <sub><a href="https://txy77.github.io/homepage/">个人主页</a></sub>
      </td>
      <td align="center" width="220">
        <a href="https://ai.ruc.edu.cn/english/FACULTYn/XinZhao/index.htm"><img src="assets/authors/xin-zhao.jpg" width="150" alt="Xin Zhao"></a><br>
        <strong>Xin Zhao</strong><br>
        <sub>中国人民大学</sub><br>
        <sub><a href="https://ai.ruc.edu.cn/english/FACULTYn/XinZhao/index.htm">教师主页</a></sub>
      </td>
    </tr>
  </table>
  <sub>人物图片来自作者公开主页。</sub>
</div>

## 方法亮点

| | CNR 提供的能力 |
|---|---|
| **受控发现** | 对比同一问题、答案均正确但展开程度不同的轨迹，减少正确性与题目难度带来的混淆。 |
| **稀疏干预** | 论文实验中调控的 MLP 神经元比例低于 1%。 |
| **冻结主干** | 不更新语言模型主干；自适应 CNR 只学习神经元级抑制系数。 |
| **两种模式** | 同时支持诊断性的固定 `alpha` 扫描和学习得到的神经元级系数。 |
| **端到端复现** | 提供六个阶段的启动脚本、结构化输出、引用元数据和自动质量检查。 |

## 主要结果

论文在 MATH 七个学科上的宏平均准确率：

| 模型 | BASE | CNR | 提升 | 被选 MLP 神经元比例 |
|---|---:|---:|---:|---:|
| DeepSeek-R1-Distill-Qwen-1.5B | 65.6 | **68.2** | **+2.6** | 0.56% |
| Qwen2.5-7B | 58.8 | **62.0** | **+3.2** | 0.42% |

<sub>以上为宏平均结果，并不表示每个学科都获得一致提升。各学科结果、对照实验、诊断性扫描及局限性请参见论文。</sub>

## CNR 流程

<div align="center">
  <img src="assets/paper-method-overview.png" width="100%" alt="论文图 2：Contrastive Neuron Regulation 五阶段流程">
  <br>
  <sub><strong>论文图 2。</strong>CNR 构造正确性受控的展开/简洁轨迹对，识别展开相关神经元，并通过固定或学习得到的抑制系数进行调控。</sub>
</div>

<br>

| 阶段 | 操作 | 入口文件 | 主要产物 |
|---:|---|---|---|
| **01** | 构造同题的展开/简洁正确轨迹对 | `collect_paired_data.py` | `paired_data.jsonl` |
| **02** | 收集推理区间 MLP 的均值/最大值/标准差激活 | `collect_activations.py` | 激活数组与元数据 |
| **03** | 使用 CAS 排序并选择展开相关神经元 | `analyze_neurons.py` | `top_neurons_positive.json` |
| **04** | 扫描固定抑制系数 | `intervene_and_eval_vllm.py` | 固定 `alpha` 评测结果 |
| **05** | 在冻结主干的情况下学习神经元级系数 | `train_neuron_factors.py` | `best_alpha.json` |
| **06** | 在测试集上评测自适应 CNR | `eval_learned_cnr.py` | 自适应 CNR 评测结果 |

被选神经元不应被简单理解为纯粹的“长度神经元”或完整推理机制。它们是在正确性受控对比下，其激活与推理展开相关的神经元；其功能作用通过干预实验进行检验。

## 快速开始

### 1. 安装环境

推荐使用 **Linux**、**Python 3.10+**、支持 CUDA 的 GPU，以及较新的 Hugging Face/vLLM 环境。

```bash
git clone https://github.com/Blancacacher/Contrastive-Neuron-Regulation.git
cd Contrastive-Neuron-Regulation

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> [!IMPORTANT]
> 完整复现实验需要较多 GPU 资源。论文实验使用 NVIDIA A800 80GB GPU。其他 Hugging Face 兼容的因果语言模型可能需要调整聊天模板或激活钩子。

### 2. 设置路径

```bash
export MODEL_KEY=qwen25_7b
export MODEL_PATH=/path/to/Qwen2.5-7B
export DATA_ROOT=/path/to/MATH
export SUBJECT=algebra
export GPU_ID=0
```

### 3. 运行六阶段流程

```bash
bash scripts/collect_pairs.sh
bash scripts/collect_activations.sh

# Qwen2.5-7B 在论文中每层选择 80 个神经元。
TOP_K_PER_LAYER=80 bash scripts/analyze_neurons.sh

bash scripts/eval_fixed_alpha.sh
bash scripts/train_learned_coefficients.sh
bash scripts/eval_learned_cnr.sh
```

启动脚本通过 `nohup` 在后台运行，并打印 PID 与日志路径。可通过对应日志文件查看进度。

## 数据与模型

代码使用本地 Hugging Face 格式模型权重和 MATH 风格的 Parquet 数据。论文实验支持：

- `DeepSeek-R1-Distill-Qwen-1.5B`
- `Qwen2.5-7B`

<details>
<summary><strong>MATH 数据目录格式</strong></summary>

```text
/path/to/MATH/
├── algebra/
│   ├── train-00000-of-00001.parquet
│   └── test-00000-of-00001.parquet
├── counting_and_probability/
├── geometry/
├── intermediate_algebra/
├── number_theory/
├── prealgebra/
└── precalculus/
```

每条数据至少应包含：

```json
{
  "problem": "...",
  "solution": "..."
}
```

列名默认为 `QUESTION_COL=problem` 与 `ANSWER_COL=solution`。

</details>

## 论文配置复现

### 神经元选择预算

| 配置 | DeepSeek-R1-Distill-Qwen-1.5B | Qwen2.5-7B |
|---|---:|---:|
| Transformer 层数 | 28 | 28 |
| MLP 中间维度 | 8,960 | 18,944 |
| 每层选择神经元数 | 50 | 80 |
| 被选神经元比例 | 0.56% | 0.42% |

### 自适应 CNR

| 超参数 | 取值 |
|---|---:|
| 开发集比例 | `0.1` |
| 训练轮数 | `3` |
| 训练 / 评测批大小 | `2` / `4` |
| 学习率 | `1e-2` |
| 正则权重 | `1e-3` |
| `alpha_min`, `alpha_max`, `alpha_init` | `0`, `1`, `0.5` |
| 最大序列长度 | `8192` |
| 精度 | `bfloat16` |
| 随机种子 | `42` |

主论文的 Contrastive Activation Score 使用统一的各分量权重，`cnr/analyze_neurons.py` 已将其设为默认值。

## 常用配置

<details>
<summary><strong>环境变量</strong></summary>

| 变量 | 说明 | 默认值 |
|---|---|---|
| `MODEL_KEY` | 输出命名空间 | `deepseek15b` |
| `MODEL_PATH` | 本地 Hugging Face 模型路径 | `/path/to/your/model` |
| `DATA_ROOT` | 本地 MATH 数据路径 | `/path/to/MATH` |
| `SUBJECT` | MATH 学科 | `algebra` |
| `GPU_ID` | GPU 编号 | `0` |
| `OUTPUT_ROOT` | 生成文件根目录 | `./outputs/${MODEL_KEY}` |
| `USE_CHAT_TEMPLATE` | 是否使用聊天模板 | `1` |
| `MAX_MODEL_LEN` | vLLM 最大模型长度 | `8192` |
| `MAX_NEW_TOKENS` | 最大生成 token 数 | `8192` |

可选学科包括 `algebra`、`counting_and_probability`、`geometry`、`intermediate_algebra`、`number_theory`、`prealgebra` 和 `precalculus`。

</details>

## 输出文件

| 产物 | 默认路径 |
|---|---|
| 配对轨迹 | `outputs/{MODEL_KEY}/paired_data_{SUBJECT}_train/paired_data.jsonl` |
| MLP 激活 | `outputs/{MODEL_KEY}/activations_{SUBJECT}_train/activations/` |
| 被选神经元 | `outputs/{MODEL_KEY}/analyze_{SUBJECT}_train/top_neurons_positive.json` |
| 固定系数评测 | `outputs/{MODEL_KEY}/eval_{SUBJECT}_test_fixed_alpha_scale/` |
| 学习得到的系数 | `outputs/{MODEL_KEY}/tune_factors_{SUBJECT}_perneuron/best_alpha.json` |
| 自适应 CNR 评测 | `outputs/{MODEL_KEY}/eval_{SUBJECT}_test_learned_cnr/` |

## 常见问题

<details>
<summary><strong>未设置 MODEL_PATH 或 DATA_ROOT</strong></summary>

```bash
MODEL_PATH=/path/to/model DATA_ROOT=/path/to/MATH \
bash scripts/collect_pairs.sh
```

</details>

<details>
<summary><strong>模型不使用聊天模板</strong></summary>

```bash
USE_CHAT_TEMPLATE=0 bash scripts/collect_pairs.sh
```

</details>

<details>
<summary><strong>CUDA 显存不足</strong></summary>

降低 `BATCH_SIZE`、`MAX_MODEL_LEN`、`MAX_NEW_TOKENS` 或 `GPU_MEMORY_UTILIZATION`：

```bash
BATCH_SIZE=32 MAX_NEW_TOKENS=4096 \
bash scripts/eval_fixed_alpha.sh
```

</details>

## 论文

**Contrastive Neuron Regulation for Chain-of-Thought Reasoning**<br>
Zitao Su、Xinyu Tang、Xin Zhao<br>
中国人民大学高瓴人工智能学院
<br>**EMNLP 2026 主会论文**

## 引用

如果本项目对你的研究有帮助，请引用：

```bibtex
@misc{su2026contrastive,
  title  = {Contrastive Neuron Regulation for Chain-of-Thought Reasoning},
  author = {Su, Zitao and Tang, Xinyu and Zhao, Xin},
  year   = {2026},
  note   = {EMNLP 2026 Main Conference}
}
```

也可以通过 GitHub 的 **Cite this repository** 菜单导出 [`CITATION.cff`](CITATION.cff) 中的引用信息。

## 贡献

欢迎提交聚焦明确的问题报告和 Pull Request。请先阅读 [`CONTRIBUTING.md`](CONTRIBUTING.md)，并避免提交数据集、模型权重、检查点、激活数据或凭据。

## 许可证

当前版本尚未指定软件许可证。在作者添加许可证之前，保留所有权利；代码公开可见并不自动授予复用、修改或再分发权限。
