import json
from pathlib import Path

# ========= 1. File paths =========
BASE_DIR = Path(__file__).resolve().parent

description_file = BASE_DIR / "apdd_description.json"
score_file = BASE_DIR / "apdd_score.json"

common_output_file = BASE_DIR / "common_records.json"
description_only_output_file = BASE_DIR / "description_only.json"
score_only_output_file = BASE_DIR / "score_only.json"


# ========= 2. Read JSON =========
def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


description_data = load_json(description_file)
score_data = load_json(score_file)


# ========= 3. Build image -> record mapping =========
desc_dict = {}
for record in description_data:
    image = record.get("image")
    if image is not None:
        desc_dict[image] = record

score_dict = {}
for record in score_data:
    image = record.get("image")
    if image is not None:
        score_dict[image] = record


# ========= 4. Set comparison =========
desc_images = set(desc_dict.keys())
score_images = set(score_dict.keys())

common_images = desc_images & score_images
desc_only_images = desc_images - score_images
score_only_images = score_images - desc_images


# ========= 5. Build the three output result sets =========
common_records = []
for image in sorted(common_images):
    merged_record = {
        "image": image,
        "description_record": desc_dict[image],
        "score_record": score_dict[image]
    }
    common_records.append(merged_record)

description_only_records = []
for image in sorted(desc_only_images):
    description_only_records.append(desc_dict[image])

score_only_records = []
for image in sorted(score_only_images):
    score_only_records.append(score_dict[image])


# ========= 6. Export JSON =========
def save_json(data, file_path):
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


save_json(common_records, common_output_file)
save_json(description_only_records, description_only_output_file)
save_json(score_only_records, score_only_output_file)


# ========= 7. Print statistics =========
print("Done")
print(f"Total description records: {len(description_data)}")
print(f"Total score records: {len(score_data)}")
print(f"Intersection records (common_records): {len(common_records)}")
print(f"Only in description: {len(description_only_records)}")
print(f"Only in score: {len(score_only_records)}")

print("\nOutput files written:")
print(f"- {common_output_file.name}")
print(f"- {description_only_output_file.name}")
print(f"- {score_only_output_file.name}")


# ========= 8. Print filenames not in the intersection =========
print("\n" + "=" * 60)
print("Image filenames only in description (not in intersection):")
if desc_only_images:
    for image in sorted(desc_only_images):
        print(image)
else:
    print("None")

print("\n" + "=" * 60)
print("Image filenames only in score (not in intersection):")
if score_only_images:
    for image in sorted(score_only_images):
        print(image)
else:
    print("None")
