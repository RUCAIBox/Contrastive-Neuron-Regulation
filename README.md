# Contrastive Neuron Regulation for Chain-of-Thought Reasoning

[![Quality checks](https://github.com/Blancacacher/Contrastive-Neuron-Regulation/actions/workflows/quality.yml/badge.svg)](https://github.com/Blancacacher/Contrastive-Neuron-Regulation/actions/workflows/quality.yml)

Official implementation of **Contrastive Neuron Regulation (CNR)**, a sparse neuron-level framework for regulating chain-of-thought (CoT) reasoning while keeping the model backbone frozen.

CNR identifies **reasoning-expansion-associated MLP neurons** from correctness-controlled trajectory-expansion pairs, and regulates these neurons during generation through suppressive scaling. The repository includes the core pipeline for pair construction, activation collection, neuron scoring, fixed-coefficient intervention, learned-coefficient training, and learned-CNR evaluation.

## Paper

**Contrastive Neuron Regulation for Chain-of-Thought Reasoning**  
Zitao Su, Xinyu Tang, and Xin Zhao  
Gaoling School of Artificial Intelligence, Renmin University of China

Across seven MATH subjects, adaptive CNR improves macro-average accuracy from **65.6 to 68.2** on DeepSeek-R1-Distill-Qwen-1.5B and from **58.8 to 62.0** on Qwen2.5-7B, while intervening on less than 1% of MLP neurons. See the paper for the complete experimental setup, baselines, and limitations.

## Overview

CNR follows the pipeline below:

1. **Construct correctness-controlled trajectory-expansion pairs**  
   For each problem, sample multiple CoT trajectories, keep correct solutions, and construct same-question trajectory-expansion pairs.

2. **Collect MLP activations**  
   Run the model on retained pairs and save reasoning-span MLP activations.

3. **Score and select neurons**  
   Compute contrastive activation scores and select reasoning-expansion-associated neurons.

4. **Evaluate fixed-alpha CNR**  
   Apply fixed suppressive scaling to selected neurons during generation.

5. **Train learned coefficients**  
   Learn neuron-level suppressive coefficients with the backbone model frozen.

6. **Evaluate learned-coefficient CNR**  
   Apply learned neuron-level coefficients to test-set generation.

## Repository Structure

```text
CNR/
├── .github/
│   └── workflows/
│       └── quality.yml
├── cnr/
│   ├── __init__.py
│   ├── model_utils.py
│   ├── collect_paired_data.py
│   ├── collect_activations.py
│   ├── analyze_neurons.py
│   ├── intervene_and_eval_vllm.py
│   ├── train_neuron_factors.py
│   └── eval_learned_cnr.py
├── scripts/
│   ├── collect_pairs.sh
│   ├── collect_activations.sh
│   ├── analyze_neurons.sh
│   ├── eval_fixed_alpha.sh
│   ├── train_learned_coefficients.sh
│   └── eval_learned_cnr.sh
├── CITATION.cff
├── CONTRIBUTING.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

The release targets Linux, Python 3.10+, CUDA-capable GPUs, and recent Hugging Face/vLLM environments. The full experiments are GPU intensive; the paper reports using NVIDIA A800 80GB GPUs.

Create an isolated Python environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The code is designed for local HuggingFace-format models and vLLM-based generation. Please make sure your environment has access to the model weights and the MATH dataset.

Typical dependencies include:

```text
torch
transformers
vllm
datasets
numpy
scipy
pandas
tqdm
pyyaml
sympy
```

## Data Format

The code expects MATH-style data. Each subject should be stored under a separate directory, for example:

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

Each example should contain at least the following fields:

```json
{
  "problem": "...",
  "solution": "..."
}
```

By default, the scripts use:

```bash
QUESTION_COL=problem
ANSWER_COL=solution
```

## Model Paths

The scripts do not contain hard-coded local paths. You should provide your own paths through environment variables.

Example:

```bash
MODEL_PATH=/path/to/Qwen2.5-7B
DATA_ROOT=/path/to/MATH
```

Supported models in our experiments include:

```text
DeepSeek-R1-Distill-Qwen-1.5B
Qwen2.5-7B
```

Other HuggingFace-compatible causal language models may also work, but may require adjusting chat-template and activation-hook behavior.

## Quick Start

Run the commands below from the repository root. They launch jobs in the background with `nohup`; follow the log path printed by each script. The example runs the CNR pipeline for one subject.

### 1. Collect trajectory-expansion pairs

```bash
MODEL_KEY=qwen25_7b \
MODEL_PATH=/path/to/Qwen2.5-7B \
DATA_ROOT=/path/to/MATH \
SUBJECT=algebra \
GPU_ID=0 \
bash scripts/collect_pairs.sh
```

This creates:

```text
outputs/qwen25_7b/paired_data_algebra_train/paired_data.jsonl
```

### 2. Collect MLP activations

```bash
MODEL_KEY=qwen25_7b \
MODEL_PATH=/path/to/Qwen2.5-7B \
SUBJECT=algebra \
GPU_ID=0 \
bash scripts/collect_activations.sh
```

This creates:

```text
outputs/qwen25_7b/activations_algebra_train/
```

### 3. Analyze neurons

```bash
MODEL_KEY=qwen25_7b \
SUBJECT=algebra \
GPU_ID=0 \
bash scripts/analyze_neurons.sh
```

This creates:

```text
outputs/qwen25_7b/analyze_algebra_train/top_neurons_positive.json
```

### 4. Evaluate fixed-alpha CNR

```bash
MODEL_KEY=qwen25_7b \
MODEL_PATH=/path/to/Qwen2.5-7B \
DATA_ROOT=/path/to/MATH \
SUBJECT=algebra \
GPU_ID=0 \
bash scripts/eval_fixed_alpha.sh
```

By default, the script evaluates:

```text
alpha = 1.0, 0.9, 0.8, ..., 0.0
```

The output is saved under:

```text
outputs/qwen25_7b/eval_algebra_test_fixed_alpha_scale/
```

### 5. Train learned neuron-level coefficients

```bash
MODEL_KEY=qwen25_7b \
MODEL_PATH=/path/to/Qwen2.5-7B \
DATA_ROOT=/path/to/MATH \
SUBJECT=algebra \
GPU_ID=0 \
bash scripts/train_learned_coefficients.sh
```

This creates:

```text
outputs/qwen25_7b/tune_factors_algebra_perneuron/best_alpha.json
```

### 6. Evaluate learned-coefficient CNR

```bash
MODEL_KEY=qwen25_7b \
MODEL_PATH=/path/to/Qwen2.5-7B \
DATA_ROOT=/path/to/MATH \
SUBJECT=algebra \
GPU_ID=0 \
bash scripts/eval_learned_cnr.sh
```

The output is saved under:

```text
outputs/qwen25_7b/eval_algebra_test_learned_cnr/
```

## Environment Variables

All scripts can be configured through environment variables.

Common variables:

| Variable | Description | Default |
|---|---|---|
| `MODEL_KEY` | Output namespace, e.g. `qwen25_7b` or `deepseek15b` | `deepseek15b` |
| `MODEL_PATH` | Local HuggingFace model path | `/path/to/your/model` |
| `DATA_ROOT` | Local MATH dataset path | `/path/to/MATH` |
| `SUBJECT` | MATH subject name | `algebra` |
| `GPU_ID` | GPU index | `0` |
| `OUTPUT_ROOT` | Output directory | `./outputs/${MODEL_KEY}` |
| `USE_CHAT_TEMPLATE` | Whether to apply chat template | `1` |
| `MAX_MODEL_LEN` | vLLM maximum model length | `8192` |
| `MAX_NEW_TOKENS` | Maximum generation tokens | `8192` |

Valid subjects:

```text
algebra
counting_and_probability
geometry
intermediate_algebra
number_theory
prealgebra
precalculus
```

## Paper Configuration

The wrapper scripts are configurable and include practical defaults. For the main paper configuration, use the following values where applicable:

| Setting | DeepSeek-R1-Distill-Qwen-1.5B | Qwen2.5-7B |
|---|---:|---:|
| Layers | 28 | 28 |
| MLP neurons selected per layer | 50 | 80 |
| Selected-neuron ratio | 0.56% | 0.42% |

Shared adaptive-CNR settings are `DEV_RATIO=0.1`, `TRAIN_BATCH_SIZE=2`, `EVAL_BATCH_SIZE=4`, `EPOCHS=3`, `LR=1e-2`, `REG_LAMBDA=1e-3`, `ALPHA_INIT=0.5`, `ALPHA_MIN=0`, `ALPHA_MAX=1`, `MAX_LENGTH=8192`, and `BF16=1`. The main-paper Contrastive Activation Score uses uniform component weights, which are the defaults in `cnr/analyze_neurons.py`.

For Qwen2.5-7B, override the layer-wise budget when analyzing neurons:

```bash
MODEL_KEY=qwen25_7b TOP_K_PER_LAYER=80 bash scripts/analyze_neurons.sh
```

## Main Output Files

### Paired data

```text
outputs/{MODEL_KEY}/paired_data_{SUBJECT}_train/paired_data.jsonl
```

Each line stores a retained correctness-controlled trajectory-expansion pair.

### Activations

```text
outputs/{MODEL_KEY}/activations_{SUBJECT}_train/
```

Stores MLP activations used for neuron scoring.

### Selected neurons

```text
outputs/{MODEL_KEY}/analyze_{SUBJECT}_train/top_neurons_positive.json
```

Stores selected reasoning-expansion-associated neurons.

### Fixed-alpha evaluation

```text
outputs/{MODEL_KEY}/eval_{SUBJECT}_test_fixed_alpha_scale/
```

Stores fixed-coefficient intervention results.

### Learned coefficients

```text
outputs/{MODEL_KEY}/tune_factors_{SUBJECT}_perneuron/best_alpha.json
```

Stores learned neuron-level suppressive coefficients.

### Learned-CNR evaluation

```text
outputs/{MODEL_KEY}/eval_{SUBJECT}_test_learned_cnr/
```

Stores learned-coefficient CNR test results.

## Notes on CNR

CNR uses correctness-controlled trajectory-expansion pairs for neuron identification. In the released implementation, each pair is instantiated from correct trajectories of the same problem by selecting a more elaborated trajectory and a correctness-matched reference trajectory.

The selected neurons are not assumed to be pure length neurons or complete reasoning mechanisms. They are neurons whose activations are associated with reasoning expansion under the controlled contrast. Their functional role is tested through suppressive intervention during generation.

## Troubleshooting

### Model path not set

If you see:

```text
[ERROR] Please set MODEL_PATH.
```

Run the script with:

```bash
MODEL_PATH=/path/to/model bash scripts/xxx.sh
```

### Dataset path not set

If you see:

```text
[ERROR] Please set DATA_ROOT.
```

Run the script with:

```bash
DATA_ROOT=/path/to/MATH bash scripts/xxx.sh
```

### Chat template mismatch

If the model does not require a chat template, run with:

```bash
USE_CHAT_TEMPLATE=0 bash scripts/xxx.sh
```

### Out-of-memory errors

Try reducing:

```bash
BATCH_SIZE
MAX_MODEL_LEN
MAX_NEW_TOKENS
GPU_MEMORY_UTILIZATION
```

For example:

```bash
BATCH_SIZE=32 MAX_NEW_TOKENS=4096 bash scripts/eval_fixed_alpha.sh
```

## Citation

If you use this code, please cite our paper:

```bibtex
@misc{su2026contrastive,
  title        = {Contrastive Neuron Regulation for Chain-of-Thought Reasoning},
  author       = {Su, Zitao and Tang, Xinyu and Zhao, Xin},
  year         = {2026},
  note         = {Manuscript}
}
```

GitHub's **Cite this repository** menu can also export the metadata in `CITATION.cff`.

## License

No software license has been specified for this release. Unless and until the authors add a license, all rights are reserved; source availability does not grant permission to reuse, modify, or redistribute the code.
