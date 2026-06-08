"""
Download evaluation images from HuggingFace and save them to package_1_images/ using the filenames in 1.jsonl
Usage: python download_images.py
"""
import json
from pathlib import Path
from datasets import load_dataset

JSONL_PATH = Path("data/eval_text/1.jsonl")
OUTPUT_DIR = Path("data/eval_text/package_1_images")
HF_DATASET  = "A111LEn/5703-test"

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Read the jsonl and extract the expected filenames in order
    image_names = []
    with open(JSONL_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                image_names.append(json.loads(line)["image"])

    print(f"Need to download {len(image_names)} images")

    # Load the HuggingFace dataset (streaming, memory-efficient)
    print("Connecting to the HuggingFace dataset...")
    ds = load_dataset(HF_DATASET, split="test")

    assert len(ds) == len(image_names), \
        f"Dataset row count mismatch: HF={len(ds)}, jsonl={len(image_names)}"

    # Save images by index
    skipped = 0
    for i, (row, fname) in enumerate(zip(ds, image_names)):
        out_path = OUTPUT_DIR / fname
        if out_path.exists():
            skipped += 1
            continue
        img = row["image"]  # PIL.Image
        img.save(out_path)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(image_names)} done")

    print(f"Download complete! Saved {len(image_names)-skipped} new, skipped {skipped} existing")
    print(f"Image directory: {OUTPUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
