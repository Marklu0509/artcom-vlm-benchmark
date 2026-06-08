# Training_evaluator_outputs

The complete pipeline and key experimental results for LoRA fine-tuning **Qwen3-VL-8B-Thinking** on aesthetic commentary, together with our in-house evaluation benchmark **ArtcomBench**.

---

## Directory Overview

```
.
├── README.md                # This file
├── requirements/            # Two dependency sets: training / evaluation
│   ├── environment.yml             # Full conda env export for training
│   ├── training_requirements.txt   # Training pip freeze
│   ├── eval_requirements.txt       # Minimal evaluation dependencies
│   └── README.md
├── evaluation/              # ArtcomBench evaluation pipeline source
│   ├── run_vllm_offline.sh         # Qwen3-VL offline inference + Stage A-D
│   ├── run_artimuse_offline.sh     # ArtiMuse baseline offline inference + Stage A-D
│   ├── prompts/                    # Stage A/B/C prompts
│   └── data/eval_text/1.jsonl      # Test-set text (images not committed)
├── eval_results/            # Three key evaluation runs (~15 MB each)
│   ├── artimuse-all1/              # ArtiMuse baseline
│   ├── base-all1/                  # Qwen3-VL-8B-Thinking base weights
│   └── qwen3vl-8b-aesthetic-all1/  # LoRA fine-tuned weights (this project's result)
├── training/                # LoRA training config + data + launch scripts
│   ├── configs/qwen3vl_8b_lora_train.yaml
│   ├── configs/qwen3vl_8b_lora_smoketest.yaml
│   ├── scripts/launch_train.sh
│   ├── scripts/inference_test.py
│   └── data/sft_train.jsonl        # 2,482 SFT samples (text + relative image paths only)
└── training_results/        # Full LoRA training logs + curves + summaries
    ├── trainer_log.jsonl / trainer_state.json
    ├── training_loss.png / training_eval_loss.png
    ├── all_results.json / train_results.json / eval_results.json
    ├── train.log / tensorboard/
    └── model_card.md
```

> **Training framework**: this project builds on [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) `0.9.5.dev0` (third-party). It is **not bundled** in this repo — install it separately (see [`training/README.md`](training/README.md)).

> **Not committed**: evaluation images (`data/eval_images/`), SFT training images, model weights (Qwen3-VL-8B-Thinking base ~17 GB, LoRA adapter 167 MB), and intermediate `checkpoint-{N}` directories (~500 MB each). Images are copyrighted data; weights can be downloaded or reproduced via the paths in `training/README.md`.

---

## 1. Environment Setup

```bash
# Training
conda env create -f requirements/environment.yml -n llama_factory
conda activate llama_factory
# Install LLaMA-Factory 0.9.5.dev0 (cloned separately)
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory && pip install -e ".[torch,metrics]" --no-deps

# Evaluation
pip install -r requirements/eval_requirements.txt
# vLLM path (Qwen3-VL)
bash evaluation/install_vllm.sh
# ArtiMuse path
pip install "transformers>=4.46" "torch>=2.4"
```

Key versions: Python 3.11.15 · PyTorch 2.8.0+cu128 · transformers 5.2.0 · peft 0.18.1 · llamafactory 0.9.5.dev0.

---

## 2. Training Pipeline (Qwen3-VL-8B-Thinking LoRA SFT)

See [`training/README.md`](training/README.md) for details. Key points:

1. **Data format**: sharegpt-style JSONL, each record holding `messages` + `images`. This repo provides `training/data/sft_train.jsonl` (2,482 records, ~20 MB, **images not included**). Register it in LLaMA-Factory's `data/dataset_info.json` using `training/data/dataset_info_snippet.json` (key=`apdd_aesthetic_thinking`).
2. **Config**: `training/configs/qwen3vl_8b_lora_train.yaml`
   - `finetuning_type: lora`, `lora_rank: 16`, `lora_alpha: 32`, `lora_target: all`
   - `template: qwen3_vl_nothink`, `cutoff_len: 4096`
   - `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 8`, `lr: 1e-4`, `epochs: 3`, bf16 + gradient checkpointing
3. **Launch**:
   ```bash
   bash training/scripts/launch_train.sh            # Foreground full training
   bash training/scripts/launch_train.sh smoketest  # 5-step self-check (~8 min)
   bash training/scripts/launch_train.sh nohup      # Background full training
   ```
   The launch script automatically merges `dataset_info_snippet.json` into LLaMA-Factory's `data/dataset_info.json`.

### Training curves and artifacts

`training_results/` contains the full `Qwen3-VL-8B + LoRA SFT` training artifacts for this repo:

| File | Contents |
|---|---|
| `training_loss.png` | Training loss curve (444 steps) |
| `training_eval_loss.png` | Validation loss curve |
| `trainer_log.jsonl` | loss / lr / epoch at each logging step |
| `trainer_state.json` | Full training state (including eval checkpoints) |
| `all_results.json` · `train_results.json` · `eval_results.json` | Summary metrics |
| `train.log` | Full LLaMA-Factory stdout log (442 KB) |
| `tensorboard/` | TensorBoard event files |
| `model_card.md` | Trainer-generated model card |

Key numbers (from `all_results.json`):

| Metric | Value |
|---|---|
| epoch | 3.0 |
| total steps | 444 |
| final train_loss | 1.472 |
| final eval_loss | **1.352** |
| training time | 2 h 29 min (≈ 8,952 s) |
| total FLOs | 8.53e17 |

Eval-loss trend at steps 80 / 160 / 240 / 320 / 400: 1.591 → 1.432 → 1.380 → 1.359 → 1.352 (steadily decreasing, then plateauing).

> **Not committed**: the LoRA adapter (`adapter_model.safetensors`, 167 MB) and 5 intermediate checkpoints (~2.5 GB total). Section 4 below reports the fine-tuned weights' evaluation performance.

---

## 3. Evaluation Pipeline (ArtcomBench Stage A → D)

See [`evaluation/README.md`](evaluation/README.md). Four stages overall:

```
Stage A  per-image candidate text generation (vLLM / ArtiMuse local inference)
Stage B  split candidate into claims along 10 dimension headings
Stage C  judge API bidirectional scoring (precision: candidate↔gold, recall: gold↔candidate)
Stage D  aggregate sample → corpus metrics
```

Two entry-point scripts:

```bash
# Qwen3-VL series (base / fine-tuned)
bash evaluation/run_vllm_offline.sh

# ArtiMuse baseline (InternVL-3 fork)
bash evaluation/run_artimuse_offline.sh
```

Each run's `outputs/<run_name>/` produces:

| File | Meaning |
|---|---|
| `candidate_texts.jsonl` | Stage A: generated 10-dimension commentary text |
| `candidate_claims.jsonl` | Stage B: split per-claim units |
| `judged_results.jsonl` | Stage C: raw bidirectional judge verdicts |
| `sample_metrics.jsonl` | Stage D: per-image metrics |
| `corpus_metrics.json` | Stage D: corpus-wide aggregated metrics (10-dim LF, claim recall, faithfulness, score MAE / Spearman) |
| `score_metrics.json` | Separately extracted overall score-regression metrics |

Test-set text input: `evaluation/data/eval_text/1.jsonl` (499 images, with gold commentary / gold score / image path).

---

## 4. Key Experimental Results

The table below is from `eval_results/*/corpus_metrics.json` (n≈499 samples, full test set):

| Model | Faithful Precision (soft) | Evidence Grounding | LF Perception | LF Cognition | LF Emotion | Claim Recall | Score MAE ↓ | Score Spearman ↑ |
|---|---|---|---|---|---|---|---|---|
| ArtiMuse (baseline)                          | 0.508 | 0.481 | 0.553 | 0.460 | 0.442 | 0.425 | **1.002** | **0.617** |
| Qwen3-VL-8B-Thinking (base)                  | 0.444 | 0.312 | 0.499 | 0.384 | 0.499 | 0.597 | 2.469 | 0.484 |
| **Qwen3-VL-8B + LoRA SFT (this work)**       | **0.793** | **0.709** | **0.880** | **0.729** | **0.764** | **0.869** | 1.021 | 0.546 |

Highlights:
- On text-commentary quality metrics (Faithful Precision, Evidence Grounding, the 3 LF dimensions, Claim Recall), LoRA fine-tuning improves over the base Qwen3-VL by roughly **+20–40 percentage points**, leading the ArtiMuse baseline on dimensions such as Claim Recall (0.869 vs 0.425) and LF Perception (0.880 vs 0.553).
- On overall score regression: LoRA fine-tuning cuts the base model's MAE from 2.47 to 1.02 (on par with ArtiMuse); Spearman is slightly below ArtiMuse but 6 points above the base model.
- ArtiMuse, with its dedicated score head, remains strongest on overall score regression; this work achieves a clear lead on the fine-grained quality of text commentary.

Per-image fine-grained results are in `eval_results/<run>/sample_metrics.jsonl`; per-claim verdicts are in `judged_results.jsonl`.

---

## 5. Reproduction / Limitations

- Training images and the 17 GB base model weights are **not committed**; prepare them yourself following the paths in `training/README.md`.
- Evaluation images are **not committed**; the `image_path` values in `evaluation/data/eval_text/1.jsonl` are placeholder absolute paths — change them to local paths when reproducing.
- This repo's `training_results/` already includes the full training logs / curves / JSON metrics; the LoRA adapter weights and intermediate checkpoints are too large to commit.
- LLaMA-Factory is pinned to `0.9.5.dev0`. It is third-party and must be cloned/installed separately (see [`training/README.md`](training/README.md)).
