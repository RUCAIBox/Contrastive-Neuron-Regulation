# Contributing

Thank you for your interest in Contrastive Neuron Regulation.

## Reporting issues

Before opening an issue, please search existing issues and include:

- the model and dataset configuration;
- Python, PyTorch, Transformers, vLLM, and CUDA versions;
- the command you ran and the complete error message; and
- a minimal reproduction when possible.

Do not include model weights, private datasets, credentials, or other sensitive data.

## Proposing changes

Keep pull requests focused. Describe the motivation, implementation, and validation steps, and update the README when behavior or command-line options change. Run the repository checks before submitting:

```bash
python -m compileall -q cnr
bash -n scripts/*.sh
```

Large generated outputs, checkpoints, activations, datasets, and model weights must not be committed.
