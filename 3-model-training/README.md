# Qwen3-VL-8B LoRA Training Framework

A complete training framework for LoRA fine-tuning **Qwen3-VL-8B-Thinking**, built on top of [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). It covers the full pipeline: environment setup, data preparation, training configuration, and inference testing.

## Repository Structure

```
├── config.sh                          # Path configuration (edit this for your machine)
├── setup.sh                           # One-click install script
├── inference_test.py                  # Inference verification script
├── configs/
│   ├── qwen3vl_8b_lora_smoketest.yaml # Smoke test config (5 steps, verifies env)
│   └── qwen3vl_8b_lora_train.yaml     # Full training config template
├── scripts/
│   ├── download_model.sh              # Download model weights
│   ├── run_smoketest.sh               # Run smoke test
│   └── run_train.sh                   # Run full training in the background
├── data/
│   ├── mllm_demo.json                 # Sample multimodal dataset (5 image-text dialogues)
│   └── mllm_demo_data/                # Sample images
└── checkpoints/
    └── qwen3vl_8b_lora_smoketest/     # Reference smoke test training results
```

## Quick Start

### Step 1: Edit path configuration

Edit `config.sh` and set the paths to the actual locations on your machine:

```bash
# Directory holding the model weights
export MODEL_PATH="/your/path/to/Qwen3-VL-8B-Thinking"

# LLaMA-Factory clone directory
export LLAMA_FACTORY_DIR="/your/path/to/LLaMA-Factory"

# Checkpoint output directory (SSD recommended)
export OUTPUT_ROOT="/your/path/to/checkpoints"

# Conda environment path (or use the environment name)
export CONDA_ENV_PATH="/your/path/to/conda_envs/llama_factory"
```

### Step 2: Install the environment

```bash
bash setup.sh
```

The script handles everything automatically: Miniconda install → conda env creation → PyTorch install → LLaMA-Factory install.

> If conda already exists, the install step is skipped and the environment is created directly.
> On servers in mainland China, you can replace the GitHub clone URL in `setup.sh` with a `https://gh-proxy.com/`-prefixed mirror.

### Step 3: Download the model

```bash
bash scripts/download_model.sh
```

Mainland China environments use ModelScope (faster); other environments use HuggingFace.

### Step 4: Prepare the dataset

**Option A: Use the bundled sample dataset (ready to use)**

Copy the files under `data/` into LLaMA-Factory's data directory:

```bash
cp data/mllm_demo.json "${LLAMA_FACTORY_DIR}/data/"
cp -r data/mllm_demo_data "${LLAMA_FACTORY_DIR}/data/"
```

`mllm_demo` is already registered by default in LLaMA-Factory's `dataset_info.json`, so no extra configuration is needed.

**Option B: Use your own dataset**

1. Format your data as sharegpt-style JSON:

```json
[
  {
    "messages": [
      {"role": "user",      "content": "<image>What does this image show?"},
      {"role": "assistant", "content": "The image shows..."}
    ],
    "images": ["/abs/path/to/image.jpg"]
  }
]
```

2. Register it in `${LLAMA_FACTORY_DIR}/data/dataset_info.json`:

```json
"my_dataset": {
  "file_name": "/abs/path/to/my_data.json",
  "formatting": "sharegpt",
  "columns": {"messages": "messages", "images": "images"},
  "tags": {"role_tag": "role", "content_tag": "content",
           "user_tag": "user", "assistant_tag": "assistant"}
}
```

3. Set `dataset: my_dataset` in `configs/qwen3vl_8b_lora_train.yaml`.

### Step 5: Verify inference (optional)

```bash
source config.sh
_activate_env
python inference_test.py
```

A successful description of the sample image means the model loads correctly.

### Step 6: Smoke test (recommended first)

```bash
bash scripts/run_smoketest.sh
```

Runs 5 training steps (~8 minutes) to verify the full training pipeline runs without errors.

### Step 7: Full training

Edit the key parameters in `configs/qwen3vl_8b_lora_train.yaml`:

```yaml
dataset: my_dataset          # Replace with your dataset
num_train_epochs: 3.0        # Number of epochs
template: qwen3_vl_nothink   # Plain dialogue / qwen3_vl for chain-of-thought
```

Start training in the background (survives SSH disconnects):

```bash
bash scripts/run_train.sh
```

Watch training progress:

```bash
source config.sh
tail -f "${TRAIN_OUTPUT}/train.log"
```

---

## Training Configuration Reference

| Parameter | Smoke Test | Full Training | Notes |
|------|-----------|---------|------|
| `lora_rank` | 8 | 16 | Higher is better but uses more VRAM |
| `per_device_train_batch_size` | 1 | 1 | Limited by VRAM |
| `gradient_accumulation_steps` | 1 | 8 | Effective batch size = 8 |
| `num_train_epochs` | 1 | 3 | Adjust as needed |
| `template` | `qwen3_vl_nothink` | `qwen3_vl_nothink` | See notes below |

**Choosing `template`:**
- `qwen3_vl_nothink`: dataset is plain Q&A without chain-of-thought
- `qwen3_vl`: dataset contains `<think>...</think>`-formatted chain-of-thought

---

## Requirements

| Component | Version |
|------|------|
| Python | 3.11 |
| PyTorch | 2.8.0+cu128 |
| transformers | ≥ 5.0.0 |
| peft | ≥ 0.18.0 |
| accelerate | ≥ 1.0.0 |
| trl | ≥ 0.24.0 |
| CUDA | 12.8 |
| VRAM | ≥ 20GB (RTX 5090 / H20 both work) |

---

## Reference Smoke Test Results

The `checkpoints/qwen3vl_8b_lora_smoketest/` directory contains results from a 5-step smoke test run on an RTX 5090:

- `train_results.json`: training metrics (loss, runtime, etc.)
- `trainer_state.json`: training state history
- `training_loss.png`: loss curve
- `adapter_config.json`: LoRA adapter configuration

---

## FAQ

**Q: `llamafactory-cli` not found after activating conda?**

```bash
source config.sh && _activate_env
which llamafactory-cli
```

If it is still not found, make sure `setup.sh` ran `pip install -e .` while the correct conda environment was activated.

**Q: Out of memory (OOM)?**

Reduce parameters in `configs/qwen3vl_8b_lora_train.yaml`:
```yaml
per_device_train_batch_size: 1   # Already the minimum
gradient_accumulation_steps: 4   # Reduce moderately
image_max_pixels: 131072         # Lower the max image resolution (was 262144)
cutoff_len: 2048                  # Reduce the context length
```

**Q: Model download is very slow?**

```bash
# Download manually with ModelScope
pip install modelscope
modelscope download --model Qwen/Qwen3-VL-8B-Thinking --local_dir "${MODEL_PATH}"
```

**Q: GitHub clone of LLaMA-Factory fails?**

Edit the clone command in `setup.sh` to add a mirror prefix:
```bash
git clone https://gh-proxy.com/https://github.com/hiyouga/LLaMA-Factory.git "${LLAMA_FACTORY_DIR}"
```
