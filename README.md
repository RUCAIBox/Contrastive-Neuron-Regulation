<div align="center">
  <img src="assets/cnr-hero-v2.png" width="100%" alt="Contrastive Neuron Regulation: sparse, backbone-frozen control of reasoning trajectories">

  <h1>Contrastive Neuron Regulation for Chain-of-Thought Reasoning</h1>

  <p><strong>Discover expansion-associated neurons. Regulate them sparsely. Keep the backbone frozen.</strong></p>

  <p>
    <img src="https://img.shields.io/badge/EMNLP%202026-Main%20Conference-7C3AED?style=flat-square" alt="EMNLP 2026 Main Conference">
    <a href="https://github.com/Blancacacher/Contrastive-Neuron-Regulation/actions/workflows/quality.yml"><img src="https://img.shields.io/github/actions/workflow/status/Blancacacher/Contrastive-Neuron-Regulation/quality.yml?branch=main&amp;style=flat-square&amp;label=quality" alt="Quality checks"></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.10+">
    <img src="https://img.shields.io/badge/PyTorch-research-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/vLLM-eager%20hooks-6C63FF?style=flat-square" alt="vLLM eager hooks">
    <a href="CITATION.cff"><img src="https://img.shields.io/badge/citation-CFF-4C8CBF?style=flat-square" alt="Citation metadata"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-22C55E?style=flat-square" alt="MIT License"></a>
  </p>

  <p>
    <a href="#highlights">Highlights</a> ·
    <a href="#results-at-a-glance">Results</a> ·
    <a href="#how-cnr-works">Method</a> ·
    <a href="#quick-start">Quick start</a> ·
    <a href="#reproducing-the-paper-configuration">Reproduction</a> ·
    <a href="#citation">Citation</a>
  </p>

  <p><strong>English</strong> | <a href="README_zh.md">简体中文</a></p>
</div>

---

This repository is the official implementation of **Contrastive Neuron Regulation (CNR)**, accepted to the **EMNLP 2026 Main Conference**. CNR is a sparse neuron-level framework for controlling how chain-of-thought (CoT) trajectories unfold: it builds correctness-controlled expanded/concise trajectory pairs, identifies MLP neurons associated with reasoning expansion, and suppresses only those neurons during generation.

> [!TIP]
> **Accepted to the EMNLP 2026 Main Conference.**

> [!NOTE]
> The release contains the core end-to-end pipeline: pair construction, activation collection, neuron scoring, fixed-coefficient intervention, adaptive coefficient learning, and evaluation.

## Highlights

| | What CNR provides |
|---|---|
| **Controlled discovery** | Compares expanded and concise *correct* trajectories for the same problem, reducing correctness and difficulty confounds. |
| **Sparse intervention** | Regulates fewer than 1% of MLP neurons in the reported experiments. |
| **Frozen backbone** | Never updates the language-model backbone; adaptive CNR learns only neuron-level suppression coefficients. |
| **Two operating modes** | Supports diagnostic fixed-`alpha` sweeps and learned neuron-specific coefficients. |
| **Reproducible pipeline** | Includes configurable launchers for all six stages, structured outputs, citation metadata, and automated static checks. |

## Results at a glance

Macro-average accuracy across the seven MATH subjects reported in the paper:

| Model | BASE | CNR | Gain | Selected MLP neurons |
|---|---:|---:|---:|---:|
| DeepSeek-R1-Distill-Qwen-1.5B | 65.6 | **68.2** | **+2.6** | 0.56% |
| Qwen2.5-7B | 58.8 | **62.0** | **+3.2** | 0.42% |

<sub>Results are macro averages, not uniform gains on every subject. See the paper for subject-wise results, controls, diagnostic sweeps, and limitations.</sub>

## How CNR works

<div align="center">
  <img src="assets/paper-method-overview.png" width="100%" alt="Figure 2 from the paper: the five-stage Contrastive Neuron Regulation pipeline">
  <br>
  <sub><strong>Figure 2.</strong> CNR constructs correctness-controlled expanded/concise pairs, identifies expansion-associated neurons, and regulates them with fixed or learned suppression coefficients.</sub>
</div>

<br>

| Stage | Operation | Entry point | Main artifact |
|---:|---|---|---|
| **01** | Construct same-question expanded/concise correct pairs | `collect_paired_data.py` | `paired_data.jsonl` |
| **02** | Collect reasoning-span MLP mean/max/std activations | `collect_activations.py` | activation arrays + metadata |
| **03** | Rank expansion-associated neurons with CAS | `analyze_neurons.py` | `top_neurons_positive.json` |
| **04** | Sweep fixed suppressive coefficients | `intervene_and_eval_vllm.py` | fixed-`alpha` evaluations |
| **05** | Learn neuron-specific coefficients with a frozen backbone | `train_neuron_factors.py` | `best_alpha.json` |
| **06** | Evaluate adaptive CNR on the test split | `eval_learned_cnr.py` | learned-CNR evaluations |

The selected neurons are not assumed to be pure “length neurons” or complete reasoning mechanisms. They are neurons whose activations are associated with expansion under a correctness-controlled contrast; their functional role is tested through intervention.

## Quick start

### 1. Install

The release targets **Linux**, **Python 3.10+**, CUDA-capable GPUs, and recent Hugging Face/vLLM environments.

```bash
git clone https://github.com/Blancacacher/Contrastive-Neuron-Regulation.git
cd Contrastive-Neuron-Regulation

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> [!IMPORTANT]
> Full reproduction is GPU intensive. The paper reports experiments on NVIDIA A800 80GB GPUs. Other Hugging Face-compatible causal LMs may require changes to chat templates or activation hooks.

### 2. Configure paths

```bash
export MODEL_KEY=qwen25_7b
export MODEL_PATH=/path/to/Qwen2.5-7B
export DATA_ROOT=/path/to/MATH
export SUBJECT=algebra
export GPU_ID=0
```

### 3. Run the six-stage pipeline

```bash
bash scripts/collect_pairs.sh
bash scripts/collect_activations.sh

# The paper uses 80 neurons/layer for Qwen2.5-7B.
TOP_K_PER_LAYER=80 bash scripts/analyze_neurons.sh

bash scripts/eval_fixed_alpha.sh
bash scripts/train_learned_coefficients.sh
bash scripts/eval_learned_cnr.sh
```

The launchers run jobs in the background with `nohup` and print the PID and log path. Follow the corresponding log file to monitor progress.

## Data and model setup

The code expects local Hugging Face-format model weights and MATH-style Parquet files. Supported models in the reported experiments are:

- `DeepSeek-R1-Distill-Qwen-1.5B`
- `Qwen2.5-7B`

<details>
<summary><strong>Expected MATH directory layout</strong></summary>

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

Each example must contain at least:

```json
{
  "problem": "...",
  "solution": "..."
}
```

The column names default to `QUESTION_COL=problem` and `ANSWER_COL=solution`.

</details>

## Reproducing the paper configuration

### Neuron-selection budget

| Setting | DeepSeek-R1-Distill-Qwen-1.5B | Qwen2.5-7B |
|---|---:|---:|
| Transformer layers | 28 | 28 |
| MLP intermediate dimension | 8,960 | 18,944 |
| Selected neurons per layer | 50 | 80 |
| Selected-neuron ratio | 0.56% | 0.42% |

### Adaptive CNR

| Hyperparameter | Value |
|---|---:|
| Development ratio | `0.1` |
| Epochs | `3` |
| Training / evaluation batch size | `2` / `4` |
| Learning rate | `1e-2` |
| Regularization weight | `1e-3` |
| `alpha_min`, `alpha_max`, `alpha_init` | `0`, `1`, `0.5` |
| Maximum sequence length | `8192` |
| Precision | `bfloat16` |
| Random seed | `42` |

### Correction to the released CAS defaults

When preparing the initial code release, we inadvertently set all five Contrastive Activation Score (CAS) coefficients to `+1` and described the weights as uniform in the README. The main experiments used Equation (4), which adds the mean difference term and subtracts the other four terms. The corrected defaults restore that configuration.

Appendix D.2 lists the weight magnitudes. The implementation sums the five weighted terms, so the coefficients below already include the signs from Equation (4).

| Feature | Python option | Shell override | Default |
|---|---|---|---:|
| Mean difference | `--w_mean_delta` | `W_MEAN_DELTA` | +0.30 |
| Paired effect size | `--w_paired_d` | `W_PAIRED_D` | -0.25 |
| Directional consistency | `--w_consistency` | `W_CONSISTENCY` | -0.25 |
| Statistical reliability, −log₁₀(p) | `--w_pvalue` | `W_PVALUE` | -0.10 |
| Nonnegative length correlation | `--w_length_corr` | `W_LENGTH_CORR` | -0.10 |

The separate weights for fusing the mean, maximum and standard deviation scores remain `0.5, 0.3, 0.2`. The launcher inherits the Python defaults unless overridden. Check `config.score_weights` in `neuron_rankings_positive.json` for the effective coefficients.

The old defaults can change which neurons are selected. If you used them, preserve your existing outputs and rerun step 3 in a separate output directory using the same saved pairs and activations. Compare `top_neurons_positive.json` by layer. If the sets change, regenerate the affected downstream results, including adaptive coefficient training and evaluation. To reproduce the original release defaults, set all five shell overrides above to `1`.

## Configuration reference

<details>
<summary><strong>Common environment variables</strong></summary>

| Variable | Description | Default |
|---|---|---|
| `MODEL_KEY` | Output namespace | `deepseek15b` |
| `MODEL_PATH` | Local Hugging Face model path | `/path/to/your/model` |
| `DATA_ROOT` | Local MATH dataset path | `/path/to/MATH` |
| `SUBJECT` | MATH subject | `algebra` |
| `GPU_ID` | GPU index | `0` |
| `OUTPUT_ROOT` | Root for generated artifacts | `./outputs/${MODEL_KEY}` |
| `USE_CHAT_TEMPLATE` | Apply the tokenizer chat template | `1` |
| `MAX_MODEL_LEN` | vLLM maximum model length | `8192` |
| `MAX_NEW_TOKENS` | Maximum generation tokens | `8192` |
| `BATCH_SIZE` | Per-stage batch size | stage-dependent |

Valid subjects are `algebra`, `counting_and_probability`, `geometry`, `intermediate_algebra`, `number_theory`, `prealgebra`, and `precalculus`.

</details>

<details>
<summary><strong>Useful stage-specific overrides</strong></summary>

```bash
# Pair construction
N_SAMPLES=8 TEMPERATURE=0.7 TOP_P=0.95 \
MIN_EXPANSION_RATIO=1.5 bash scripts/collect_pairs.sh

# Activation collection
DTYPE=bfloat16 MAX_SEQ_LEN=8192 BATCH_SIZE=4 \
bash scripts/collect_activations.sh

# Neuron analysis
TOP_K_PER_LAYER=80 ACT_STAT=fused TEST_NAME=ttest \
bash scripts/analyze_neurons.sh

# Fixed-coefficient sweep
ALPHA_VALUES=1.0,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1,0.0 \
bash scripts/eval_fixed_alpha.sh
```

</details>

## Output map

| Artifact | Default path |
|---|---|
| Paired trajectories | `outputs/{MODEL_KEY}/paired_data_{SUBJECT}_train/paired_data.jsonl` |
| MLP activations | `outputs/{MODEL_KEY}/activations_{SUBJECT}_train/activations/` |
| Selected neurons | `outputs/{MODEL_KEY}/analyze_{SUBJECT}_train/top_neurons_positive.json` |
| Fixed-`alpha` evaluation | `outputs/{MODEL_KEY}/eval_{SUBJECT}_test_fixed_alpha_scale/` |
| Learned coefficients | `outputs/{MODEL_KEY}/tune_factors_{SUBJECT}_perneuron/best_alpha.json` |
| Adaptive-CNR evaluation | `outputs/{MODEL_KEY}/eval_{SUBJECT}_test_learned_cnr/` |

## Repository map

<details>
<summary><strong>Show repository structure</strong></summary>

```text
Contrastive-Neuron-Regulation/
├── assets/
│   ├── cnr-hero-v2.png
│   ├── cnr-hero.svg
│   └── paper-method-overview.png
├── cnr/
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
├── .github/workflows/quality.yml
├── CITATION.cff
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── README_zh.md
└── requirements.txt
```

</details>

## Troubleshooting

<details>
<summary><strong>MODEL_PATH or DATA_ROOT is not set</strong></summary>

Pass the paths before the launcher:

```bash
MODEL_PATH=/path/to/model DATA_ROOT=/path/to/MATH \
bash scripts/collect_pairs.sh
```

</details>

<details>
<summary><strong>The model does not use a chat template</strong></summary>

```bash
USE_CHAT_TEMPLATE=0 bash scripts/collect_pairs.sh
```

</details>

<details>
<summary><strong>CUDA out of memory</strong></summary>

Reduce `BATCH_SIZE`, `MAX_MODEL_LEN`, `MAX_NEW_TOKENS`, or `GPU_MEMORY_UTILIZATION`:

```bash
BATCH_SIZE=32 MAX_NEW_TOKENS=4096 \
bash scripts/eval_fixed_alpha.sh
```

</details>

## Paper

**Contrastive Neuron Regulation for Chain-of-Thought Reasoning**<br>
Zitao Su, Xinyu Tang, and Xin Zhao<br>
Gaoling School of Artificial Intelligence, Renmin University of China<br>
**EMNLP 2026 Main Conference**

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{su2026contrastive,
  title  = {Contrastive Neuron Regulation for Chain-of-Thought Reasoning},
  author = {Su, Zitao and Tang, Xinyu and Zhao, Xin},
  year   = {2026},
  note   = {EMNLP 2026 Main Conference}
}
```

GitHub's **Cite this repository** menu can also export the metadata in [`CITATION.cff`](CITATION.cff).

## Contributing

Focused bug reports and pull requests are welcome. Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) and avoid committing datasets, model weights, checkpoints, activations, or credentials.

## License

This project is released under the [MIT License](LICENSE).
