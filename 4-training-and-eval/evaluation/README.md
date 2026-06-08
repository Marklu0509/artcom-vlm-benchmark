# ArtcomBench Evaluation Pipeline

A 4-stage evaluation framework for the "aesthetic commentary generation" task. Input = (image, gold_commentary, gold_score); output = candidate commentary quality metrics + overall score-regression metrics.

## Pipeline Overview

```
Stage A  per-image candidate text generation
         ├── vLLM path (run_vllm_offline.sh / vllm_offline.py)  for Qwen3-VL / Qwen2.5-VL, etc.
         └── ArtiMuse path (run_artimuse_offline.sh / artimuse_offline.py)
                                       │
                                       ▼
Stage B  split candidate text into a claim list along 10 dimension headings
         (done automatically inside run_*.py; logic in eval_pipeline.py:split_by_headings)
                                       │
                                       ▼
Stage C  judge API bidirectional scoring (precision + recall)
         - precision: is each candidate claim supported in the gold text
         - recall:    is each gold claim covered by the candidate
         - also have the judge give the whole candidate a 1-10 score (compared to gold_score)
         JUDGE_BACKEND can be deepseek / qwen / any OpenAI-compatible endpoint
                                       │
                                       ▼
Stage D  aggregate sample → corpus metrics (metrics.py)
         - Faithful Precision (soft)
         - Evidence Grounding
         - LF (Perception / Cognition / Emotion)
         - Claim Recall
         - Score MAE / Spearman
```

10 dimension headings in order (used for Stage B splitting):
`Layout and Composition · Space and Perspective · Light and Shadow · Color · Details and Texture · Theme and Logic · Mood · The Overall · Creativity · Sense of Order`

## Key Files

| File | Role |
|---|---|
| `run_vllm_offline.sh` / `run_vllm_offline.py` / `vllm_offline.py` | Qwen3-VL and similar models via vLLM offline batch chat |
| `run_artimuse_offline.sh` / `run_artimuse_offline.py` / `artimuse_offline.py` | ArtiMuse baseline via transformers per-image inference |
| `eval_pipeline.py` | Shared Stage B/C/D flow |
| `metrics.py` | Metric definitions and aggregation |
| `prompts.py` + `prompts/*.md` | Stage A/B/C prompts |
| `schemas.py` | Pydantic structured outputs for the judge API |
| `config.py` | Default paths, judge backend presets |
| `merge_lora.py` | Merge the LoRA adapter back into the base model for vLLM loading |
| `local_inference.py` | Single-image local debug inference |
| `install_vllm.sh` | vLLM + CUDA install script |
| `fix_claims_dedup.py` | Deduplicate / repair candidate_claims (optional) |

## Usage

```bash
# 1) Prepare the test set: change image_path in evaluation/data/eval_text/1.jsonl to local paths
# 2) Prepare the judge: export JUDGE_API_KEY / JUDGE_BASE_URL (defaults to DeepSeek, can switch to Qwen)
export JUDGE_API_KEY=...
export JUDGE_BASE_URL=https://api.deepseek.com/v1
export JUDGE_BACKEND=deepseek      # or qwen / openai

# Qwen3-VL series (base, or LoRA-merged weights)
#   After editing MODEL_PATH / RUN_NAME at the top of run_vllm_offline.sh:
bash run_vllm_offline.sh

# ArtiMuse baseline
bash run_artimuse_offline.sh
```

Outputs are written to `outputs/<RUN_NAME>/`, with a structure identical to this repo's `../eval_results/`.

## Mapping to `eval_results/`

| run_name | Model |
|---|---|
| `artimuse-all1` | ArtiMuse baseline (InternVL-3 fork) |
| `base-all1` | Qwen3-VL-8B-Thinking base weights |
| `qwen3vl-8b-aesthetic-all1` | Qwen3-VL-8B-Thinking + LoRA SFT (this project's result) |

See Section 4 of the repo root `README.md` for the main metric comparison.
