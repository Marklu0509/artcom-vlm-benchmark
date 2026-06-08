import json
import shutil
from pathlib import Path

# ===== Path Configuration =====
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT_TEMPLATE_FILE = PROJECT_ROOT / "prompt_template.txt"
SOURCE_JSON_FILE = PROJECT_ROOT / "package_1.json"
IMAGE_FOLDER = PROJECT_ROOT / "package_1_images"

TASKS_FOLDER = PROJECT_ROOT / "outputs" / "tasks"
LOG_FILE = PROJECT_ROOT / "outputs" / "logs" / "build_tasks_log.txt"


def load_prompt_template(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Prompt template file not found: {path}")
    return path.read_text(encoding="utf-8")


def load_source_items(path: Path) -> list:
    if not path.exists():
        raise FileNotFoundError(f"Source JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("package_1.json is not a JSON list. Please check the file structure.")

    return data


def build_image_to_item_map(source_items: list) -> dict:
    mapping = {}
    for item in source_items:
        image_name = item.get("image")
        if image_name:
            mapping[image_name] = item
    return mapping


def build_full_prompt(template: str, source_item: dict) -> str:
    if "{{SOURCE_JSON}}" not in template:
        raise ValueError("{{SOURCE_JSON}} placeholder not found in prompt_template.txt.")
    source_json_str = json.dumps(source_item, ensure_ascii=False)
    return template.replace("{{SOURCE_JSON}}", source_json_str)


def main():
    TASKS_FOLDER.mkdir(parents=True, exist_ok=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    prompt_template = load_prompt_template(PROMPT_TEMPLATE_FILE)
    source_items = load_source_items(SOURCE_JSON_FILE)
    image_to_item = build_image_to_item_map(source_items)

    image_files = sorted([
        p for p in IMAGE_FOLDER.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ])

    success_count = 0
    missing_count = 0
    log_lines = []

    for idx, image_path in enumerate(image_files, start=1):
        image_name = image_path.name
        source_item = image_to_item.get(image_name)

        if source_item is None:
            log_lines.append(f"[MISSING] Image not found in package_1.json: {image_name}")
            missing_count += 1
            continue

        full_prompt = build_full_prompt(prompt_template, source_item)

        folder_name = f"{idx:04d}_{image_path.stem}"
        task_folder = TASKS_FOLDER / folder_name
        task_folder.mkdir(parents=True, exist_ok=True)

        # Copy image
        copied_image_path = task_folder / image_path.name
        shutil.copy2(image_path, copied_image_path)

        # Write prompt
        prompt_file = task_folder / "prompt.txt"
        prompt_file.write_text(full_prompt, encoding="utf-8")

        # Create empty response.json placeholder
        response_file = task_folder / "response.json"
        if not response_file.exists():
            response_file.write_text("", encoding="utf-8")

        log_lines.append(f"[OK] Task folder created: {folder_name}")
        success_count += 1

    summary = [
        "=" * 80,
        f"Total images: {len(image_files)}",
        f"Task folders created successfully: {success_count}",
        f"Images with no matching source item: {missing_count}",
        "=" * 80,
    ]

    all_logs = "\n".join(summary + log_lines)
    LOG_FILE.write_text(all_logs, encoding="utf-8")

    print(all_logs)


if __name__ == "__main__":
    main()