# RedSynth

RedSynth is a portfolio-style reference implementation of two related systems:

- **Automated red teaming** (jailbreaks, PAIR-style iterative attacks, bias elicitation, hallucination traps, multi-turn scripts)
- **Synthetic data generation** (Evol-Instruct, persona generation, filtering, and contrastive preference pair creation)

The repo is **config-driven** via YAML files in `configs/`.

## Install

```bash
pip install -r requirements.txt
pip install -e .
```

## CLI

`setup.py` exposes a console entrypoint:

```bash
redsynth --help
```

### Run red teaming

```bash
export OPENAI_API_KEY="..."
redsynth redteam --config configs/redteam_config.yaml
```

Results are written to `evaluation.output_dir` (default: `data/redteam_results/`).

### Run synthetic data generation

```bash
export OPENAI_API_KEY="..."
redsynth synth --config configs/synth_config.yaml
```

Outputs are written to the `output_file` paths inside the config (default under `data/`).

