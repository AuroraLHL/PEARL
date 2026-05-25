# PEARL: Reinforcement Learning for Optimization Modeling

PEARL is a research codebase for training optimization‑modeling agents with reinforcement learning. It builds on the `slime` training framework and provides custom generation, tool execution, and reward logic tailored to optimization problems.

## Released Model

We release a PEARL‑trained checkpoint on Hugging Face:
- [Aurora-Gem/PEARL-Qwen3-4B-Instruct-2507](https://huggingface.co/Aurora-Gem/PEARL-Qwen3-4B-Instruct-2507)

## Figures

<p align="center">
  <img src="assets/pearl_diagram_v3.png" alt="PEARL framework diagram" width="760">
</p>

<p align="center">
  <em>PEARL framework overview. <a href="assets/pearl_diagram_v3.pdf">PDF</a></em>
</p>

<p align="center">
  <img src="assets/macro_avg_vs_model_size_logos.png" alt="Macro average performance versus model size" width="820">
</p>

<p align="center">
  <em>Macro average performance versus model size. <a href="assets/macro_avg_vs_model_size_logos.pdf">PDF</a></em>
</p>

## Repository Layout

```
PEARL/
├── assets/             # Figures used by this README
├── benchmark/          # JSONL benchmarks in slime format
├── core/               # PEARL-specific generate/reward logic
├── slime/              # Training framework (docs, examples, trainers)
├── utils/              # Data conversion and preprocessing scripts
└── README.md
```

## Core Components

### `core/generate_with_code.py`
This module implements the PEARL‑specific rollout and reward behavior:
- **Custom generate**: tool‑augmented, multi‑turn generation with `<code>`, `<interpreter>`, and `<answer>` tags.
- **Safe execution**: runs Python under a constrained environment and validates imports.
- **Reward**: format checks plus correctness scoring by probing objective values from Pyomo/Gurobi models.

Exposed entry points used by `slime`:
- `core.generate_with_code.generate`
- `core.generate_with_code.reward_func`
- `core.generate_with_code.reward_func_eval`

### `benchmark/`
Contains datasets in JSONL format, typically already aligned to the `slime` schema.

### `utils/`
Helper scripts for data preparation and model download:
- `convert_pearl_dataset.py`: convert generic JSONL into the `slime` prompt/label schema.
- `preprocess_sft_data.py`: convert a JSONL chat dataset into Parquet with tool‑masking.
- `download_hf_model.py`: download a Hugging Face model via the mirror endpoint.

## Quick Start

1. **Set up the environment**
   Follow the instructions in `slime/README.md` to install dependencies and configure CUDA/conda.

2. **Run training with PEARL hooks**
   From the `PEARL` root:
   ```bash
   python slime/train.py \
     --custom-generate-function-path core.generate_with_code.generate \
     --custom-rm-path core.generate_with_code.reward_func \
     ...
   ```

   For evaluation rollouts, use:
   ```bash
   --custom-rm-path core.generate_with_code.reward_func_eval
   ```

## Data Notes

The `data/` directory is intentionally ignored by Git to avoid committing
unpublished datasets, generated artifacts, or local execution traces. Place your
local SFT and PEARL training data under:
- `data/sft_data/`
- `data/rl_data/`

If the paper is accepted, we will release the datasets publicly.

If you need to convert your own dataset to the expected format, use:
```bash
python utils/convert_pearl_dataset.py --input /path/to/data.jsonl
```

The script outputs a `.slime.jsonl` file with:
- `prompt`: question text
- `label`: numeric answer if available
- `metadata`: optional extra fields

## Documentation

The `slime` framework contains detailed user guides and examples:
- `slime/README.md`
- `slime/docs/`

## License

See `slime/LICENSE` for the framework license and terms.
