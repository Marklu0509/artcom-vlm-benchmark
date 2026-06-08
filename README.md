# ArtCom — A Vision-Language Benchmark & Fine-Tuning Pipeline for Aesthetic Art Commentary

An end-to-end system for teaching a vision-language model (VLM) to write **faithful, grounded aesthetic commentary** on artworks — and for **measuring how faithful that commentary actually is**.

It covers the full lifecycle: data annotation → exploratory analysis → LoRA fine-tuning of **Qwen3-VL-8B-Thinking** → a custom faithfulness benchmark (**ArtcomBench**) → human-validation tooling.

> **Team project (8 members)**, originally developed as six separate repositories. This monorepo consolidates the full pipeline for readability. I contributed across the pipeline (data annotation → model training → evaluation).

---

## Why this is interesting

Most image-aesthetics models output a single score. The hard part is generating **language** that is actually supported by what's in the image, instead of art-historical hallucination. This project:

- Builds a **claim-level faithfulness benchmark** that scores generated commentary against gold observations/claims along 10 aesthetic dimensions (precision, evidence grounding, per-level faithfulness, claim recall) plus score regression.
- Shows that a **LoRA-fine-tuned Qwen3-VL-8B** beats both its own base model and a dedicated baseline (ArtiMuse) on text-commentary quality by **+20–40 percentage points**.

---

## Pipeline

```
┌─────────────────────┐   ┌──────────────┐   ┌──────────────────┐
│ 1. Data Annotation  │──▶│ 2. Data EDA  │──▶│ 3. Model Training │
│  build SFT dataset  │   │  distribution│   │  Qwen3-VL-8B LoRA │
│  + response schema  │   │  analysis    │   │  (LLaMA-Factory)  │
└─────────────────────┘   └──────────────┘   └──────────────────┘
                                                       │
                                                       ▼
┌────────────────────────┐   ┌─────────────────────────────────────┐
│ 6. Validation Sampling │◀──│ 4 & 5. Training + ArtcomBench Eval   │
│  human-validation +    │   │  Stage A→D LLM-judge faithfulness    │
│  Cohen's kappa         │   │  benchmark (precision / recall / LF) │
└────────────────────────┘   └─────────────────────────────────────┘
```

| # | Folder | Stage | What it does |
|---|--------|-------|--------------|
| 1 | [`1-data-annotation`](1-data-annotation) | Data annotation | Build the multimodal SFT dataset + response schema |
| 2 | [`2-data-eda`](2-data-eda) | Exploratory analysis | Category / quality-level distribution, crosstabs, plots |
| 3 | [`3-model-training`](3-model-training) | Training (standalone) | Reproducible Qwen3-VL-8B LoRA training framework |
| 4 | [`4-training-and-eval`](4-training-and-eval) | Training + evaluation | Production LoRA run + the ArtcomBench evaluation pipeline |
| 5 | [`5-benchmark-eval`](5-benchmark-eval) | Benchmark | Standalone ArtcomBench faithfulness evaluation harness |
| 6 | [`6-validation-sampling`](6-validation-sampling) | Human validation | Random sampling + inter-annotator agreement (Cohen's κ) |

Each folder has its own README with details.

---

## Tech stack

- **Model**: Qwen3-VL-8B-Thinking (vision-language), LoRA fine-tuning
- **Training**: [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) `0.9.5.dev0` (third-party; installed separately, not vendored here), PyTorch 2.8 + CUDA 12.8, bf16 + gradient checkpointing
- **Inference**: vLLM (offline batch) for Qwen3-VL; transformers for the ArtiMuse baseline
- **Evaluation**: LLM-as-judge (DeepSeek / Qwen backends), Pydantic structured outputs, micro-averaged metrics
- **Analysis**: pandas, matplotlib

---

## Key results

LoRA fine-tuning vs. base model and the ArtiMuse baseline (n ≈ 499, full test set; from `4-training-and-eval/eval_results/*/corpus_metrics.json`):

| Model | Faithful Precision | Evidence Grounding | LF Perception | LF Cognition | LF Emotion | Claim Recall | Score MAE ↓ | Score Spearman ↑ |
|---|---|---|---|---|---|---|---|---|
| ArtiMuse (baseline) | 0.508 | 0.481 | 0.553 | 0.460 | 0.442 | 0.425 | **1.002** | **0.617** |
| Qwen3-VL-8B (base) | 0.444 | 0.312 | 0.499 | 0.384 | 0.499 | 0.597 | 2.469 | 0.484 |
| **Qwen3-VL-8B + LoRA SFT (this work)** | **0.793** | **0.709** | **0.880** | **0.729** | **0.764** | **0.869** | 1.021 | 0.546 |

- On text-commentary quality (faithfulness, grounding, claim recall), LoRA fine-tuning improves over the base model by **+20–40 pp** and leads the ArtiMuse baseline on most dimensions.
- It also cuts overall score-regression error (MAE 2.47 → 1.02), matching ArtiMuse's dedicated score head.

Full training curves and per-claim verdicts are committed under `4-training-and-eval/training_results/` and `eval_results/`.

---

## Reproduction & limitations

- **Not committed**: source images (copyrighted), base model weights (~17 GB), and LoRA adapter weights — too large / licensed. Text data, configs, scripts, training logs, and evaluation outputs are all included.
- The training framework (LLaMA-Factory) is third-party and installed separately — see [`3-model-training`](3-model-training) and [`4-training-and-eval`](4-training-and-eval).
- Image paths in the `*.jsonl` data files are placeholder absolute paths; point them at your local image directory when reproducing.
