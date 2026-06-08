# Requirements / Environment Reproduction

This directory provides dependency lists for two independent environments:

| File | Purpose |
|---|---|
| `environment.yml` | Full conda env export for training (`conda env export --no-builds`), including Python version, conda channels, and pip dependencies |
| `training_requirements.txt` | A plain `pip freeze` of the training environment, for pure-pip installs into an existing Python |
| `eval_requirements.txt` | Minimal Python dependencies for the evaluation pipeline (judge API calls + schema validation) |

## Training Environment (LLaMA-Factory + Qwen3-VL)

Reproducing via conda is recommended:

```bash
conda env create -f environment.yml -n llama_factory
conda activate llama_factory
# Clone LLaMA-Factory separately and do an editable install (avoids reinstalling packages)
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory && pip install -e ".[torch,metrics]" --no-deps
```

> Key versions (from `training_requirements.txt`):
> Python 3.11.15 · PyTorch 2.8.0+cu128 · transformers 5.2.0 (with Qwen3VL) · peft 0.18.1 · accelerate 1.11.0 · trl 0.24.0 · llamafactory 0.9.5.dev0
>
> The training environment supports sm_90 (H20) and sm_120 (RTX 5090).

## Evaluation Environment (ArtcomBench)

The evaluation pipeline defaults to two paths: a "judge API" plus a "local inference backend":

```bash
pip install -r eval_requirements.txt
# Install extras depending on the Stage A backend you use:
#   vLLM path (Qwen3-VL series): see evaluation/install_vllm.sh
#   ArtiMuse path: pip install transformers>=4.46 torch>=2.4
```

API keys are passed via environment variables (see the top of `evaluation/run_vllm_offline.sh` / `run_artimuse_offline.sh`):

```bash
export JUDGE_API_KEY=...
export JUDGE_BASE_URL=...   # e.g. a DeepSeek / Qwen / OpenAI-compatible endpoint
```
