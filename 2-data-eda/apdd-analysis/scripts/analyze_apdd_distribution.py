import json
import re
import csv
from pathlib import Path
from collections import Counter, defaultdict


# ========= 1. File paths =========
BASE_DIR = Path(__file__).resolve().parent

common_file = BASE_DIR / "common_records.json"

category_count_file = BASE_DIR / "category_counts.csv"
level_count_file = BASE_DIR / "level_counts.csv"
category_level_file = BASE_DIR / "category_level_crosstab.csv"
category_images_file = BASE_DIR / "category_to_images.json"
parsed_records_file = BASE_DIR / "parsed_common_records.json"


# ========= 2. Read JSON =========
def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


common_records = load_json(common_file)


# ========= 3. Extract Artistic Categories from the prompt =========
def extract_artistic_categories(prompt_text):
    """
    Extract from description_record['prompt']:
    Artistic Categories: oil painting, classicism, landscapes

    Returns list[str]
    """
    if not prompt_text:
        return []

    match = re.search(r"Artistic Categories:\s*(.+)", prompt_text)
    if not match:
        return []

    categories_str = match.group(1).strip()

    # Sometimes other content follows; truncate at the newline to be safe
    categories_str = categories_str.split("\n")[0].strip()

    # Split on commas
    categories = [item.strip() for item in categories_str.split(",") if item.strip()]
    return categories


# ========= 4. Extract score level =========
def extract_level(score_record):
    """
    Prefer extracting from score_record's conversations:
    The quality of the painting is poor/fair/good/excellent.

    Falls back to 'unknown' if not found.
    """
    if not score_record:
        return "unknown"

    conversations = score_record.get("conversations", [])
    for conv in reversed(conversations):
        if conv.get("from") == "gpt":
            text = conv.get("value", "").strip().lower()

            if "poor" in text:
                return "poor"
            elif "fair" in text:
                return "fair"
            elif "good" in text:
                return "good"
            elif "excellent" in text:
                return "excellent"

    return "unknown"


# ========= 5. Extract gt_score =========
def extract_gt_score(score_record):
    if not score_record:
        return None
    return score_record.get("gt_score")


# ========= 6. Parse common_records =========
parsed_records = []

for record in common_records:
    image = record.get("image")

    description_record = record.get("description_record", {})
    score_record = record.get("score_record", {})

    prompt_text = description_record.get("prompt", "")
    categories = extract_artistic_categories(prompt_text)
    level = extract_level(score_record)
    gt_score = extract_gt_score(score_record)

    parsed_records.append({
        "image": image,
        "categories": categories,
        "level": level,
        "gt_score": gt_score
    })


# ========= 7. Count categories =========
category_counter = Counter()

for record in parsed_records:
    for category in record["categories"]:
        category_counter[category] += 1


# ========= 8. Count levels =========
level_counter = Counter()

for record in parsed_records:
    level_counter[record["level"]] += 1


# ========= 9. Count category -> level distribution =========
category_level_counter = defaultdict(Counter)

for record in parsed_records:
    level = record["level"]
    for category in record["categories"]:
        category_level_counter[category][level] += 1


# ========= 10. Map category -> images =========
category_to_images = defaultdict(list)

for record in parsed_records:
    image = record["image"]
    for category in record["categories"]:
        category_to_images[category].append(image)


# ========= 11. Save parsed_records for downstream analysis =========
with open(parsed_records_file, "w", encoding="utf-8") as f:
    json.dump(parsed_records, f, ensure_ascii=False, indent=2)


# ========= 12. Export category_counts.csv =========
with open(category_count_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["category", "count"])
    for category, count in sorted(category_counter.items(), key=lambda x: (-x[1], x[0])):
        writer.writerow([category, count])


# ========= 13. Export level_counts.csv =========
level_order = ["poor", "fair", "good", "excellent", "unknown"]

with open(level_count_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["level", "count"])
    for level in level_order:
        writer.writerow([level, level_counter.get(level, 0)])


# ========= 14. Export category_level_crosstab.csv =========
all_levels = ["poor", "fair", "good", "excellent", "unknown"]

with open(category_level_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["category"] + all_levels)

    for category in sorted(category_level_counter.keys()):
        row = [category]
        for level in all_levels:
            row.append(category_level_counter[category].get(level, 0))
        writer.writerow(row)


# ========= 15. Export category_to_images.json =========
with open(category_images_file, "w", encoding="utf-8") as f:
    json.dump(category_to_images, f, ensure_ascii=False, indent=2)


# ========= 16. Print summary to console =========
print("=" * 60)
print("Analysis complete")
print(f"Input file: {common_file.name}")
print(f"Total records: {len(parsed_records)}")

print("\nCategory counts (descending):")
for category, count in sorted(category_counter.items(), key=lambda x: (-x[1], x[0])):
    print(f"{category}: {count}")

print("\nLevel counts:")
for level in level_order:
    print(f"{level}: {level_counter.get(level, 0)}")

print("\nExported files:")
print(f"- {parsed_records_file.name}")
print(f"- {category_count_file.name}")
print(f"- {level_count_file.name}")
print(f"- {category_level_file.name}")
print(f"- {category_images_file.name}")
print("=" * 60)