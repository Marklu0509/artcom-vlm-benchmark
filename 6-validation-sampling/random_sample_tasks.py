import json
import random
import shutil
from pathlib import Path


# =========================
# User Settings
# =========================

INPUT_DIR = "/Users/tangyifeng/Desktop/26S1/COMP5703/Task_1/Task_2_DataCheck/tasks"

PACKAGE_NAME = "Package_1_YIFENG"

SEED = 5703

SAMPLE_PERCENT = 5.0

# If OUTPUT_DIR is None, output will be created next to INPUT_DIR:
# INPUT_DIR/../Validation_Samples/package_1
OUTPUT_DIR = None

# If True, old output folder will be removed and regenerated
OVERWRITE_OUTPUT = True


# =========================
# Script Settings
# =========================

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def prepare_output_dir(output_dir: Path):
    """Prepare output directory, optionally overwrite old results."""
    if output_dir.exists():
        if OVERWRITE_OUTPUT:
            print(f"[Overwrite] Removing old output directory: {output_dir}")
            shutil.rmtree(output_dir)
        else:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}\n"
                f"Set OVERWRITE_OUTPUT = True if you want to overwrite."
            )

    output_dir.mkdir(parents=True, exist_ok=True)


def find_image_file(task_folder: Path) -> Path | None:
    """Find one image file inside a task folder."""
    image_files = [
        file for file in task_folder.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if len(image_files) == 0:
        return None

    if len(image_files) > 1:
        print(f"[Warning] Multiple image files found in {task_folder}. Using: {image_files[0].name}")

    return image_files[0]


def collect_valid_tasks(input_dir: Path):
    """Collect task folders that contain both response.json and an image file."""
    valid_tasks = []

    for task_folder in sorted(input_dir.iterdir()):
        if not task_folder.is_dir():
            continue

        response_file = task_folder / "response.json"
        image_file = find_image_file(task_folder)

        if not response_file.exists():
            print(f"[Skipped] No response.json found in: {task_folder.name}")
            continue

        if image_file is None:
            print(f"[Skipped] No image file found in: {task_folder.name}")
            continue

        valid_tasks.append({
            "task_folder": task_folder,
            "response_file": response_file,
            "image_file": image_file,
            "image_id": image_file.name,
        })

    return valid_tasks


def sample_tasks(tasks, sample_percent: float, seed: int):
    """Randomly sample tasks by percentage."""
    random.seed(seed)

    sample_size = round(len(tasks) * sample_percent / 100)

    if sample_size <= 0:
        raise ValueError("Sample size is 0. Please increase SAMPLE_PERCENT.")

    if sample_size > len(tasks):
        raise ValueError("Sample size is larger than the number of valid tasks.")

    return random.sample(tasks, sample_size)


def generate_human_review_txt(response_file: Path, output_file: Path):
    """Generate a simplified text file for human validation."""
    with open(response_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    lines = []

    image_id = data.get("image", "N/A")
    lines.append("Image ID:")
    lines.append(image_id)
    lines.append("")

    lines.append("=" * 30)
    lines.append("Grounded Observations")
    lines.append("=" * 30)

    observations = data.get("observations", [])
    if observations:
        for i, obs in enumerate(observations, start=1):
            lines.append(f"{i}. {obs.get('text', '')}")
    else:
        lines.append("No observations found.")

    lines.append("")

    lines.append("=" * 30)
    lines.append("Claims")
    lines.append("=" * 30)

    claims = data.get("claims", [])
    if claims:
        for i, claim in enumerate(claims, start=1):
            support = claim.get("support_label", "N/A")
            text = claim.get("text", "")
            lines.append(f"{i}. [{support}] {text}")
    else:
        lines.append("No claims found.")

    lines.append("")

    final_outputs = data.get("final_outputs", {})

    commentary = final_outputs.get("commentary", "")
    if commentary:
        lines.append("=" * 30)
        lines.append("Commentary")
        lines.append("=" * 30)
        lines.append(commentary)
        lines.append("")

    short_summary = final_outputs.get("short_summary", "")
    if short_summary:
        lines.append("=" * 30)
        lines.append("Short Summary")
        lines.append("=" * 30)
        lines.append(short_summary)
        lines.append("")

    hard_negatives = data.get("hard_negatives", [])
    if hard_negatives:
        lines.append("=" * 30)
        lines.append("Hard Negatives")
        lines.append("=" * 30)

        for i, item in enumerate(hard_negatives, start=1):
            label = item.get("label", "N/A")
            error_type = item.get("error_type", "N/A")
            text = item.get("text", "")
            lines.append(f"{i}. [{label} | {error_type}] {text}")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def copy_sampled_tasks(sampled_tasks, output_dir: Path, package_name: str):
    """Copy sampled image and response.json into numbered subfolders."""
    prepare_output_dir(output_dir)

    print("\n========== Sampled Results ==========")
    print("package,image_id")

    for index, task in enumerate(sampled_tasks, start=1):
        target_folder = output_dir / str(index)
        target_folder.mkdir(parents=True, exist_ok=True)

        target_image_path = target_folder / task["image_file"].name
        target_response_path = target_folder / "response.json"
        target_review_path = target_folder / "human_review.txt"

        shutil.copy2(task["image_file"], target_image_path)
        shutil.copy2(task["response_file"], target_response_path)

        generate_human_review_txt(
            response_file=target_response_path,
            output_file=target_review_path
        )

        print(f"{package_name},{task['image_id']}")

    print("=====================================")


def save_sampling_log(sampled_tasks, output_dir: Path, input_dir: Path, seed: int, sample_percent: float):
    """Save sampling metadata for reproducibility."""
    log = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "package_name": PACKAGE_NAME,
        "seed": seed,
        "sample_percent": sample_percent,
        "sample_size": len(sampled_tasks),
        "sampled_images": [task["image_id"] for task in sampled_tasks],
    }

    with open(output_dir / "sampling_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    with open(output_dir / "selected_images.txt", "w", encoding="utf-8") as f:
        for task in sampled_tasks:
            f.write(task["image_id"] + "\n")


def main():
    input_dir = Path(INPUT_DIR)

    if OUTPUT_DIR is None:
        output_dir = input_dir.parent / "Validation_Samples" / PACKAGE_NAME
    else:
        output_dir = Path(OUTPUT_DIR)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    valid_tasks = collect_valid_tasks(input_dir)

    print(f"Total valid tasks found: {len(valid_tasks)}")

    sampled_tasks = sample_tasks(
        tasks=valid_tasks,
        sample_percent=SAMPLE_PERCENT,
        seed=SEED
    )

    print(f"Sample size: {len(sampled_tasks)}")

    copy_sampled_tasks(
        sampled_tasks=sampled_tasks,
        output_dir=output_dir,
        package_name=PACKAGE_NAME
    )

    save_sampling_log(
        sampled_tasks=sampled_tasks,
        output_dir=output_dir,
        input_dir=input_dir,
        seed=SEED,
        sample_percent=SAMPLE_PERCENT
    )

    print("\nSampling completed.")
    print(f"Output saved to: {output_dir}")


if __name__ == "__main__":
    main()
