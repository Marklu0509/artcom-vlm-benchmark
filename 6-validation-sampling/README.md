# CS65 Human Sampling Validation Script

This script is used to randomly sample task folders for human validation in the CS65 capstone project.

It supports a reproducible and lightweight validation workflow to assess the quality and faithfulness of GPT-generated image evaluation outputs.

---

## 1. Purpose

The script implements a simple but controlled random sampling process:

- Ensures **unbiased selection** of validation samples
- Uses a **fixed random seed** for reproducibility
- Provides structured outputs for **human review**

This is part of the validation pipeline, not the core modeling component.

---

## 2. What This Script Does

The script will:

1. Read an input `tasks` folder
2. Filter valid task folders (must contain an image + `response.json`)
3. Randomly sample a percentage of tasks
4. Copy sampled tasks into a new validation package
5. Rename sampled folders as `1`, `2`, `3`, ...
6. Copy:
   - the image file
   - `response.json`
7. Generate:
   - `human_review.txt` (simplified review content)
   - `sampling_log.json` (for reproducibility)
   - `selected_images.txt` (list of sampled IDs)
8. Print `(package, image_id)` for spreadsheet use

---

## 3. Input Structure

```
tasks/
├── task_001/
│   ├── image.jpg
│   └── response.json
├── task_002/
│   ├── image.png
│   └── response.json
...
```

Each task folder must contain:

- exactly **one image file** (`.jpg`, `.jpeg`, `.png`, `.webp`)
- one `response.json`

---

## 4. Output Structure

Example:

```
Validation_Samples/
└── package_1/
    ├── 1/
    │   ├── image.jpg
    │   ├── response.json
    │   └── human_review.txt
    ├── 2/
    ├── ...
    ├── sampling_log.json
    └── selected_images.txt
```

---

## 5. Configuration

Edit parameters at the top of `random_sample_tasks.py`:

```python
INPUT_DIR = "/path/to/tasks"
PACKAGE_NAME = "package_1"
SEED = 5703
SAMPLE_PERCENT = 5.0
OUTPUT_DIR = None
OVERWRITE_OUTPUT = True
```

### Notes

- `SEED`: ensures reproducibility
- `SAMPLE_PERCENT`: percentage of total tasks
- `OUTPUT_DIR = None`: auto-create output next to input
- `OVERWRITE_OUTPUT = True`: will delete existing output folder

---

## 6. How to Run

```bash
python3 random_sample_tasks.py
```

---

## 7. Reproducibility

The script uses a fixed random seed:

> Running the script multiple times with the same seed will produce identical samples.

All sampled IDs are saved in:

- `sampling_log.json`
- `selected_images.txt`

---

## 8. Human Review File

Each `human_review.txt` contains key fields:

- Image ID
- Grounded Observations
- Claims
- Commentary
- Short Summary
- Hard Negatives

These support evaluation of:

- factual accuracy
- faithfulness to the image
- hallucination detection
- overall usefulness

---

## 9. Limitations

- Assumes each task folder contains **one image only**
- Does not verify deep consistency between image and JSON content
- Uses simple random sampling (no stratification)

---

## 10. Summary

This script provides a:

- simple
- reproducible
- low-overhead

solution for generating human validation samples in the project pipeline.

Note: The `tasks/` and `Validation_Samples/` folders are included as placeholders. Actual data is not uploaded due to size and project constraints.
