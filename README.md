# ACE

<p align="center">
  <img src="assets/ACE.png" alt="ACE overview" width="100%">
</p>

Official implementation of **ACE**, a parameter-efficient fine-tuning method for mixture-of-experts (MoE) language models.

ACE starts with expert-wise LoRA adapters, measures expert-update similarity with linear CKA, forms communities with weighted Louvain clustering, and shares adapter computation within each community. This repository contains the minimal paper training and evaluation path; exploratory analyses, logs, checkpoints, figures, and rebuttal-only variants are excluded.

## Repository layout

- `train_ace.py`: thin ACE orchestration layer (CLI, merge callback, training loop).
- `train_baseline.py`: baseline CLI and training loop.
- `eval_ace.py`: evaluation orchestration and result writing.
- `ace/modeling.py`: model-family detection, LoRA target discovery, and MoE patches.
- `ace/training.py`: shared dataset packing and run reporting.
- `ace/runtime.py`: grouped adapter execution.
- `ace/optimizer.py`: optimizer-state migration and checkpoint synchronization.
- `ace/cka.py` and `ace/clustering.py`: CKA and weighted Louvain algorithms.
- `ace/evaluation_runtime.py`: checkpoint loading and grouped-runtime reconstruction.
- `ace/metrics.py`: task metrics and isolated code-execution helpers.
- `ace/data.py`: dataset loaders, converters, and prompt formatting.
- `configs/`: model- and sequence-length-specific paper configurations.
- `scripts/train_paper.sh`: model/task preset entry point.
- `scripts/evaluate_suite.sh`: task-suite evaluation entry point.

## Setup

Python 3.10+ and a CUDA-capable GPU are recommended. The recorded environment used CUDA 12.x.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Model weights and datasets download from Hugging Face on first use. Accept their upstream terms before running. Moonlight and Kimi require substantially more accelerator memory than OLMoE and Qwen1.5-MoE. For Kimi, install `requirements-kimi.txt` instead of the base requirements file.

## Supported reproduction matrix

| Model key | Hugging Face model | Commonsense config | Math/code config | Shared-expert LoRA |
| --- | --- | --- | --- | --- |
| `olmoe` | `allenai/OLMoE-1B-7B-0125` | `configs/olmoe.yaml` | `configs/olmoe_math.yaml` | No |
| `qwen` | `Qwen/Qwen1.5-MoE-A2.7B` | `configs/qwen.yaml` | `configs/qwen_math.yaml` | Yes |
| `moonlight` | `moonshotai/Moonlight-16B-A3B` | `configs/moonlight.yaml` | `configs/moonlight_math_code.yaml` | Yes |
| `kimi` | `moonshotai/Kimi-Linear-48B-A3B-Base` | `configs/kimi.yaml` | `configs/kimi.yaml` | Yes |

Task keys map to the training and evaluation datasets used by the scripts:

| Task key | Training dataset | Evaluation suite |
| --- | --- | --- |
| `commonsense` | `zwhe99/commonsense_170k` | CommonsenseQA, WinoGrande, ARC-C/E, BoolQ, OpenBookQA, PIQA, SIQA |
| `math` | MetaMathQA | GSM8K, MATH |
| `code` | CodeFeedback | HumanEval |
| `legal` | CaseHOLD | CaseHOLD |

## Reproduce ACE training

Run a model/task pair with positional preset keys:

```bash
bash scripts/train_paper.sh olmoe commonsense
bash scripts/train_paper.sh qwen math
bash scripts/train_paper.sh moonlight code
bash scripts/train_paper.sh olmoe legal
```

The paper defaults are rank 2, alpha 16, merge step 150, Louvain resolution 0.8, 10,000 CKA tokens, identical initialization, and CKA over `gate_proj` and `up_proj`. Override them with environment variables:

```bash
LORA_R=8 LORA_ALPHA=16 MERGE_GAMMA=0.8 GPU_ID=1 \
OUTPUT_DIR=results/qwen/commonsense/ace \
bash scripts/train_paper.sh qwen commonsense
```

The lower-level `scripts/train_ace.sh` accepts explicit `MODEL_NAME`, `DATASET`, and `CONFIG` values. Additional training flags can be supplied through `EXTRA_ARGS`.

Each completed run contains `final_checkpoint/` and CKA merge metadata under its timestamped run directory.

## Baseline and evaluation

Run the matching LoRA baseline directly:

```bash
MODEL_NAME=Qwen/Qwen1.5-MoE-A2.7B \
CONFIG=configs/qwen.yaml \
EXTRA_ARGS="--include_shared_expert_lora" \
bash scripts/train_baseline.sh
```

`EXTRA_ARGS` may select another baseline, such as `--use_dora`, `--use_adalora`, or `--use_pissa`.

Evaluate every benchmark associated with the training task:

```bash
CHECKPOINT_PATH=results/qwen/commonsense/ace/<run>/final_checkpoint \
bash scripts/evaluate_suite.sh qwen commonsense
```

For one dataset, use `scripts/evaluate.sh` and set `DATASET`. Logging is local by default; append `--report_to wandb` through `EXTRA_ARGS` to enable Weights & Biases during training.

