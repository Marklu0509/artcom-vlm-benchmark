"""
Quick inference test: load Qwen3-VL-8B-Thinking and run inference on one image to verify the model works.

Usage:
    # Use default paths (read from config.sh, or pass as arguments)
    python inference_test.py

    # Specify the model path
    MODEL_PATH=/path/to/model python inference_test.py

    # Specify the test image
    TEST_IMAGE=/path/to/image.jpg python inference_test.py
"""
import os
import time
import torch
from pathlib import Path
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

# Paths are read from environment variables, falling back to the repo's sample image
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    "/root/autodl-fs/models/Qwen3-VL-8B-Thinking",
)
TEST_IMAGE = os.environ.get(
    "TEST_IMAGE",
    str(Path(__file__).parent / "data/mllm_demo_data/1.jpg"),
)


def main():
    print("=" * 60)
    print(f"Model path:  {MODEL_PATH}")
    print(f"Test image:  {TEST_IMAGE}")
    print(f"GPU:       {torch.cuda.get_device_name(0)}")
    print(f"Compute:     sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}")
    print(f"Free VRAM:   {torch.cuda.mem_get_info()[0] / 1e9:.2f} GB")
    print("=" * 60)

    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(
            f"Model path does not exist: {MODEL_PATH}\n"
            "Run bash scripts/download_model.sh to download the model, "
            "or edit MODEL_PATH in config.sh."
        )
    if not Path(TEST_IMAGE).exists():
        raise FileNotFoundError(f"Test image does not exist: {TEST_IMAGE}")

    print("\n[1/3] Loading processor...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    print(f"      Done ({time.time() - t0:.1f}s)")

    print("\n[2/3] Loading model (BF16, ~16GB VRAM)...")
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"      Done ({time.time() - t0:.1f}s)")
    print(f"      VRAM used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    print("\n[3/3] Inference test...")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": TEST_IMAGE},
                {"type": "text", "text": "Describe this image in one sentence."},
            ],
        }
    ]
    t0 = time.time()
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    output = processor.batch_decode(
        gen_ids[:, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    print(f"      Done ({time.time() - t0:.1f}s)")
    print(f"\n=== Model output ===\n{output[0]}\n")
    print("=" * 60)
    print("Inference test passed \u2713")


if __name__ == "__main__":
    main()
