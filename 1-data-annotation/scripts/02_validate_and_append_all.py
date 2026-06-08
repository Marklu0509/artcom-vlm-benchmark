import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASKS_FOLDER = PROJECT_ROOT / "outputs" / "tasks"
SOURCE_JSON_FILE = PROJECT_ROOT / "package_1.json"
FINAL_JSONL_FILE = PROJECT_ROOT / "1.jsonl"
LOG_FILE = PROJECT_ROOT / "outputs" / "logs" / "validate_and_append_log.txt"

VALID_OBS_VISUAL_TYPES = {
    "object", "region", "structure", "composition_cue", "spatial_cue",
    "light_shadow", "color", "texture", "atmosphere"
}
VALID_OBS_CERTAINTY = {"high", "medium"}
VALID_CLAIM_LEVELS = {"perception", "cognition", "emotion"}
VALID_CLAIM_DIMENSIONS = {
    "layout_composition", "space_perspective", "light_shadow", "color",
    "details_texture", "theme_logic", "mood", "overall", "creativity", "sense_of_order"
}
VALID_SUPPORT_LABELS = {"supported", "weakly_supported", "insufficient_evidence"}
VALID_HARD_NEG_LABELS = {"unsupported", "unverifiable"}
VALID_HARD_NEG_ERROR_TYPES = {
    "false_object", "false_attribute", "false_color", "false_lighting",
    "false_texture", "false_composition", "false_spatial", "false_theme_logic",
    "false_mood", "false_creativity", "art_historical_hallucination",
    "author_intent_hallucination"
}


def load_source_items(path: Path) -> list:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("package_1.json is not a JSON list.")
    return data


def build_image_map(source_items: list):
    image_map = {}
    for item in source_items:
        if "image" in item:
            image_map[item["image"]] = item
    return image_map


def load_existing_ids(jsonl_path: Path) -> set:
    existing_ids = set()
    if not jsonl_path.exists():
        return existing_ids

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "id" in obj:
                    existing_ids.add(obj["id"])
            except Exception:
                continue
    return existing_ids


def expected_id_from_image(image_name: str) -> str:
    return Path(image_name).stem


def extract_task_index(task_folder_name: str) -> str:
    """
    Extract the numeric prefix from a task folder name.
    Example:
    0016_08e094a5301443e1ac8d1692c3465d22 -> 0016
    """
    match = re.match(r"^(\d+)_", task_folder_name)
    return match.group(1) if match else task_folder_name


def try_auto_fix_known_issue(obj: dict):
    """
    Auto-fix two known recurring issues:
    1. hard_negatives placed inside final_outputs instead of at the top level
    2. id incorrectly set to the full image filename (with extension) instead of the stem
    """
    fix_messages = []

    if not isinstance(obj, dict):
        return obj, fix_messages

    fixed_obj = dict(obj)

    # Fix 1: hard_negatives placed at wrong level
    final_outputs = fixed_obj.get("final_outputs")
    if isinstance(final_outputs, dict):
        top_has_hn = "hard_negatives" in fixed_obj
        inner_has_hn = "hard_negatives" in final_outputs
        required_final_fields = {"thinking_chain", "commentary", "short_summary"}
        has_required_final_fields = required_final_fields.issubset(final_outputs.keys())

        if (not top_has_hn) and inner_has_hn and has_required_final_fields:
            fixed_final_outputs = dict(final_outputs)
            fixed_obj["hard_negatives"] = fixed_final_outputs.pop("hard_negatives")
            fixed_obj["final_outputs"] = fixed_final_outputs
            fix_messages.append("Auto-fix: moved hard_negatives from final_outputs to top level")

    # Fix 2: id incorrectly includes the file extension
    image_name = fixed_obj.get("image")
    obj_id = fixed_obj.get("id")
    if isinstance(image_name, str) and isinstance(obj_id, str):
        expected_id = expected_id_from_image(image_name)
        if obj_id == image_name and obj_id != expected_id:
            fixed_obj["id"] = expected_id
            fix_messages.append(f"Auto-fix: changed id from full filename to stem ({obj_id} -> {expected_id})")

    return fixed_obj, fix_messages


def validate_response_obj(obj: dict, image_map: dict):
    errors = []

    required_top_keys = {"id", "image", "observations", "claims", "final_outputs", "hard_negatives"}
    actual_top_keys = set(obj.keys())
    if actual_top_keys != required_top_keys:
        errors.append(f"Top-level fields mismatch. Expected {required_top_keys}, got {actual_top_keys}")

    if "image" not in obj:
        errors.append("Missing 'image' field.")
    else:
        source_by_image = image_map.get(obj["image"])
        if source_by_image is None:
            errors.append(f"image not found in package_1.json: {obj['image']}")
        else:
            expected_id = expected_id_from_image(obj["image"])
            if "id" not in obj:
                errors.append("Missing 'id' field.")
            elif obj["id"] != expected_id:
                errors.append(
                    f"id does not match image. Got id = {obj['id']}, "
                    f"but expected id derived from image = {expected_id}"
                )

    observations = obj.get("observations", [])
    claims = obj.get("claims", [])
    final_outputs = obj.get("final_outputs", {})
    hard_negatives = obj.get("hard_negatives", [])

    if not (12 <= len(observations) <= 14):
        errors.append(f"observations count out of range (expected 12-14): {len(observations)}")

    if not (11 <= len(claims) <= 12):
        errors.append(f"claims count out of range (expected 11-12): {len(claims)}")

    if len(hard_negatives) != 4:
        errors.append(f"hard_negatives count must be exactly 4, got: {len(hard_negatives)}")

    if set(final_outputs.keys()) != {"thinking_chain", "commentary", "short_summary"}:
        errors.append("final_outputs must contain exactly: thinking_chain, commentary, short_summary")

    obs_ids = set()
    for obs in observations:
        if set(obs.keys()) != {"id", "text", "boxes", "visual_type", "certainty"}:
            errors.append(f"Observation has incomplete fields: {obs.get('id')}")
            continue

        obs_ids.add(obs["id"])

        if obs["visual_type"] not in VALID_OBS_VISUAL_TYPES:
            errors.append(f"Invalid observation.visual_type: {obs['visual_type']}")
        if obs["certainty"] not in VALID_OBS_CERTAINTY:
            errors.append(f"Invalid observation.certainty: {obs['certainty']}")

    claim_dimensions_seen = set()
    level_order = []

    for claim in claims:
        if set(claim.keys()) != {"id", "level", "dimension", "text", "support_label", "source_obs_ids"}:
            errors.append(f"Claim has incomplete fields: {claim.get('id')}")
            continue

        level = claim["level"]
        dimension = claim["dimension"]
        support_label = claim["support_label"]
        source_obs_ids = claim["source_obs_ids"]

        level_order.append(level)
        claim_dimensions_seen.add(dimension)

        if level not in VALID_CLAIM_LEVELS:
            errors.append(f"Invalid claim.level: {level}")
        if dimension not in VALID_CLAIM_DIMENSIONS:
            errors.append(f"Invalid claim.dimension: {dimension}")
        if support_label not in VALID_SUPPORT_LABELS:
            errors.append(f"Invalid claim.support_label: {support_label}")

        if not isinstance(source_obs_ids, list) or not (1 <= len(source_obs_ids) <= 3):
            errors.append(f"claim.source_obs_ids count is invalid: {claim.get('id')}")
        else:
            for obs_id in source_obs_ids:
                if obs_id not in obs_ids:
                    errors.append(f"Claim references non-existent observation id: {obs_id}")

    level_rank = {"perception": 0, "cognition": 1, "emotion": 2}
    numeric_order = [level_rank.get(level, -1) for level in level_order]
    if numeric_order != sorted(numeric_order):
        errors.append("claims level order is not perception -> cognition -> emotion")

    missing_dimensions = VALID_CLAIM_DIMENSIONS - claim_dimensions_seen
    if missing_dimensions:
        errors.append(f"The following dimensions are not covered: {missing_dimensions}")

    unsupported_count = 0
    unverifiable_count = 0

    for hn in hard_negatives:
        if set(hn.keys()) != {"text", "label", "error_type"}:
            errors.append("A hard_negative entry has incomplete fields")
            continue

        label = hn["label"]
        error_type = hn["error_type"]

        if label not in VALID_HARD_NEG_LABELS:
            errors.append(f"Invalid hard_negative.label: {label}")
        if error_type not in VALID_HARD_NEG_ERROR_TYPES:
            errors.append(f"Invalid hard_negative.error_type: {error_type}")

        if label == "unsupported":
            unsupported_count += 1
        elif label == "unverifiable":
            unverifiable_count += 1

    if unsupported_count != 2:
        errors.append(f"unsupported count must be exactly 2, got {unsupported_count}")
    if unverifiable_count != 2:
        errors.append(f"unverifiable count must be exactly 2, got {unverifiable_count}")

    return errors


def main():
    source_items = load_source_items(SOURCE_JSON_FILE)
    image_map = build_image_map(source_items)
    existing_ids = load_existing_ids(FINAL_JSONL_FILE)
    existing_count_before = len(existing_ids)

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    task_folders = sorted([p for p in TASKS_FOLDER.iterdir() if p.is_dir()])

    appended_count = 0
    skipped_count = 0
    failed_count = 0
    fixed_count = 0
    failed_task_names = []
    failed_task_indices = []
    log_lines = []

    for task_folder in task_folders:
        response_file = task_folder / "response.json"
        task_index = extract_task_index(task_folder.name)

        if not response_file.exists():
            log_lines.append(f"[SKIP] {task_folder.name} no response.json found")
            skipped_count += 1
            continue

        raw_text = response_file.read_text(encoding="utf-8").strip()

        if not raw_text:
            log_lines.append(f"[SKIP] {task_folder.name} response.json is still empty")
            skipped_count += 1
            continue

        try:
            obj = json.loads(raw_text)
        except Exception as e:
            log_lines.append(f"[FAIL] {task_folder.name} JSON parse error: {e}")
            failed_count += 1
            failed_task_names.append(task_folder.name)
            failed_task_indices.append(task_index)
            continue

        obj, fix_messages = try_auto_fix_known_issue(obj)
        if fix_messages:
            fixed_count += 1
            for msg in fix_messages:
                log_lines.append(f"[FIXED] {task_folder.name}: {msg}")
            response_file.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")

        errors = validate_response_obj(obj, image_map)

        if errors:
            log_lines.append(f"[FAIL] {task_folder.name} validation failed:")
            for err in errors:
                log_lines.append(f"    - {err}")
            failed_count += 1
            failed_task_names.append(task_folder.name)
            failed_task_indices.append(task_index)
            continue

        if obj["id"] in existing_ids:
            log_lines.append(f"[SKIP] {task_folder.name} already exists in 1.jsonl: {obj['id']}")
            skipped_count += 1
            continue

        with FINAL_JSONL_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

        existing_ids.add(obj["id"])
        log_lines.append(f"[OK] {task_folder.name} appended to 1.jsonl")
        appended_count += 1

    failed_indices_text = ", ".join(failed_task_indices) if failed_task_indices else "none"
    failed_names_text = ", ".join(failed_task_names) if failed_task_names else "none"

    summary = [
        "=" * 80,
        f"Total task folders: {len(task_folders)}",
        f"Already existed before this run: {existing_count_before}",
        f"Successfully appended: {appended_count}",
        f"Auto-fixed: {fixed_count}",
        f"Skipped: {skipped_count}",
        f"Failed: {failed_count}",
        f"Cumulative total in 1.jsonl: {len(existing_ids)}",
        f"Failed task indices: {failed_indices_text}",
        f"Failed task folders: {failed_names_text}",
        "=" * 80,
    ]

    all_logs = "\n".join(log_lines + summary)
    LOG_FILE.write_text(all_logs, encoding="utf-8")
    print(all_logs)


if __name__ == "__main__":
    main()