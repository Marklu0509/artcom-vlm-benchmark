"""vLLM offline batch inference engine for the Stage-A candidate model.

Instead of starting an OpenAI server, load vLLM `LLM` in-process and use `LLM.chat()` to
batch through all candidate inference at once, returning dict[sample_id -> CandidateOutput].

Why offline batch:
  - Evaluation setting: all prompts are known upfront; no streaming / multi-client needed
  - Single in-process run; skips server start/stop / port use / health checks
  - vLLM still does continuous-batch + paged-attention internally; throughput matches the server
  - Sampling params and reasoning post-processing handled in one place

Fixes the degradation issues from the earlier server path:
  - Qwen3-VL Thinking official recommended sampling: temperature=0.6, top_p=0.95, top_k=20,
    repetition_penalty>=1.05; the old server path used temperature=0, causing severe degradation
  - chat_template.jinja drops the `<think>\\n` prefix, aligning with the LLaMA-Factory training-side
    `qwen3_vl` template
  - removed the literal `...` placeholder from the prompt
  - regex post-processing splits `<think>...</think>` out into reasoning_text,
    while candidate_text keeps the original; downstream Stage B already strips think automatically
"""

from __future__ import annotations

import base64
import logging
import re
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def _split_reasoning(text: str) -> tuple[str | None, str]:
    """Return (reasoning, full_text). full_text is left intact for downstream stages.

    Stage B's `_clean_for_claim_extraction` already strips `<think>...</think>` from
    the candidate text, so we keep `full_text` as-is and only surface `reasoning`
    separately for logging / debugging.
    """
    m = _THINK_RE.search(text)
    if not m:
        return None, text
    return m.group(1).strip(), text


def _image_media_type(name: str) -> str:
    ext = name.rsplit(".", 1)[-1].lower()
    return {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}.get(
        ext, "image/png"
    )


def _encode_image_data_url(image_path: Path) -> str:
    b64 = base64.b64encode(image_path.read_bytes()).decode()
    return f"data:{_image_media_type(image_path.name)};base64,{b64}"


class VllmCandidateEngine:
    """Wrapper around vllm.LLM for offline batched candidate generation."""

    def __init__(
        self,
        model_path: str,
        *,
        dtype: str = "bfloat16",
        max_model_len: int = 16384,
        gpu_memory_utilization: float = 0.85,
        tensor_parallel_size: int = 1,
        limit_mm_per_prompt: dict[str, int] | None = None,
        trust_remote_code: bool = True,
        seed: int = 42,
        # Sampling defaults — Qwen3 thinking-model official recommendation
        temperature: float = 0.1,
        top_p: float = 0.95,
        top_k: int = 20,
        repetition_penalty: float = 1.05,
        presence_penalty: float = 0.0,
        max_new_tokens: int = 4096,
    ) -> None:
        from vllm import LLM, SamplingParams

        log.info(
            "[vllm-offline] Loading model: %s (dtype=%s, max_len=%d, mem_util=%.2f, tp=%d)",
            model_path, dtype, max_model_len, gpu_memory_utilization, tensor_parallel_size,
        )
        self._llm = LLM(
            model=model_path,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
            limit_mm_per_prompt=limit_mm_per_prompt or {"image": 1},
            seed=seed,
        )
        self._sampling = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            max_tokens=max_new_tokens,
            seed=seed,
            # Stop only at the canonical chat-template end-of-turn token; do NOT
            # include `</think>` here — the model is supposed to emit it.
            stop=["<|im_end|>", "<|endoftext|>"],
        )
        log.info(
            "[vllm-offline] Sampling: temp=%.2f top_p=%.2f top_k=%d rep_pen=%.2f max_tokens=%d",
            temperature, top_p, top_k, repetition_penalty, max_new_tokens,
        )

    def _build_messages(self, image_path: Path, prompt: str) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": _encode_image_data_url(image_path)},
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    def run_batch(
        self,
        items: list[tuple[str, Path]],
        prompt: str,
    ) -> dict[str, tuple[str, str | None]]:
        """Run vLLM on a batch of (sample_id, image_path) tuples.

        Returns dict[sample_id -> (full_text, reasoning_or_None)].
        Order of inputs is preserved by vLLM but we re-key by sample_id for safety.
        """
        if not items:
            return {}

        message_lists = [self._build_messages(p, prompt) for _sid, p in items]

        log.info("[vllm-offline] Submitting batch of %d prompts to vLLM …", len(items))
        outputs = self._llm.chat(message_lists, sampling_params=self._sampling)

        if len(outputs) != len(items):
            raise RuntimeError(
                f"vLLM returned {len(outputs)} outputs for {len(items)} prompts — order mismatch"
            )

        results: dict[str, tuple[str, str | None]] = {}
        for (sid, _path), out in zip(items, outputs, strict=True):
            text = out.outputs[0].text if out.outputs else ""
            reasoning, full = _split_reasoning(text)
            results[sid] = (full, reasoning)
        log.info("[vllm-offline] Batch done; %d candidate texts ready.", len(results))
        return results
