# Training: Qwen3-VL-8B-Thinking LoRA SFT

LoRA fine-tuning workflow based on LLaMA-Factory 0.9.5.dev0 (third-party, cloned separately — see below).

## Path Reference (development environment)

| Item | Path |
|---|---|
| Conda environment | `/root/autodl-fs/conda_envs/llama_factory` (reproduce with `requirements/environment.yml`) |
| LLaMA-Factory source | cloned separately from https://github.com/hiyouga/LLaMA-Factory (pin `0.9.5.dev0`) |
| Training config/scripts | this directory |
| Base model weights | `/root/autodl-fs/models/Qwen3-VL-8B-Thinking` (17 GB, **not committed**) |
| Checkpoint output | `/root/autodl-tmp/checkpoints/` (fast disk; not committed) |

## Data

- `data/sft_train.jsonl`: 2,482 multimodal SFT samples, sharegpt format:
  ```json
  {
    "messages": [
      {"role": "user", "content": "<image>You are an expert art critic ..."},
      {"role": "assistant", "content": "Layout and Composition: ...\n\nSpace and Perspective: ..."}
    ],
    "images": ["/abs/path/to/img.jpg"]
  }
  ```
  The `images` field keeps **absolute paths** but no image files are included; when reproducing, replace the path prefix with your local image directory.
- `data/dataset_info_snippet.json`: corresponds to the `apdd_aesthetic_thinking` entry in LLaMA-Factory's `data/dataset_info.json`. `scripts/launch_train.sh` merges it automatically.

## Configuration

| File | Purpose |
|---|---|
| `configs/qwen3vl_8b_lora_train.yaml` | Full training (3 epochs · lora_rank 16 · bf16 · grad ckpt) |
| `configs/qwen3vl_8b_lora_smoketest.yaml` | 5-step / 5-sample self-check |

Key hyperparameters (train yaml):

```yaml
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target: all
template: qwen3_vl_nothink       # SFT data has no <think>, so use the nothink template
cutoff_len: 4096
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1.0e-4
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.05
bf16: true
gradient_checkpointing: true
```

## Launch

```bash
# Self-check (5 steps, ~8 min)
bash scripts/launch_train.sh smoketest

# Full training (foreground)
bash scripts/launch_train.sh

# Full training (nohup background; log goes to training_results/train.log)
bash scripts/launch_train.sh nohup
```

`scripts/launch_train.sh` will:
1. Merge `data/dataset_info_snippet.json` into LLaMA-Factory's `data/dataset_info.json` so that `dataset: apdd_aesthetic_thinking` becomes available;
2. Enter the LLaMA-Factory directory and run `llamafactory-cli train <yaml>`.

## Inference / Evaluation Handoff

- `scripts/inference_test.py`: a raw transformers inference smoke test to verify the base model loads.
- After LoRA training, use the repo's `evaluation/merge_lora.py` to merge the adapter back into the base model, then feed it to `evaluation/run_vllm_offline.sh` for ArtcomBench evaluation.

## Training Logs / Curves

This repo's `training_results/` already contains the full artifacts of the project's `qwen3vl-8b-aesthetic-lora1` production run:

| File | Contents |
|---|---|
| `trainer_log.jsonl` / `trainer_state.json` | step-level loss / lr / eval checkpoints |
| `training_loss.png` / `training_eval_loss.png` | training / validation loss curves |
| `all_results.json` / `train_results.json` / `eval_results.json` | summary metrics |
| `train.log` | full LLaMA-Factory stdout log (442 KB) |
| `tensorboard/` | TensorBoard event files |
| `model_card.md` | Trainer-generated model card (with epoch × step × loss table) |

Key training stats (from `all_results.json` / `eval_results.json`):

- epoch=3.0, total_steps=444, train_loss=1.472, **eval_loss=1.352**
- train_runtime ≈ 2 h 29 min (8,952 s)
- eval-loss trend (step 80→400): 1.591 → 1.432 → 1.380 → 1.359 → **1.352**

> The LoRA adapter (`adapter_model.safetensors`, 167 MB) and 5 intermediate `checkpoint-*` directories (~2.5 GB total) are too large to commit; you can find them in your own training output directory if needed.

## Notes

- **Slow first I/O**: loading Qwen3-VL-8B on autodl-fs takes ~5 minutes; the training loop is unaffected once it starts.
- **Checkpoints write to autodl-tmp**: a fast disk to avoid I/O slowdowns; resetting the container wipes it, so copy results to autodl-fs after a production run.
- **Thinking models**: if the dataset contains `<think>` chain-of-thought, set `template` to `qwen3_vl`; otherwise use `qwen3_vl_nothink`.
- **VRAM**: BF16 LoRA uses ~18–22 GB; RTX 5090 (32 GB) / H20 (96 GB) both work.
