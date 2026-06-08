import json
from pathlib import Path
from collections import Counter, defaultdict

import pandas as pd
import matplotlib.pyplot as plt


# ========= 1. File paths =========
BASE_DIR = Path(__file__).resolve().parent

input_file = BASE_DIR / "parsed_common_records.json"
output_dir = BASE_DIR / "visualizations"
output_dir.mkdir(exist_ok=True)


# ========= 2. Read data =========
with open(input_file, "r", encoding="utf-8") as f:
    records = json.load(f)

df = pd.DataFrame(records)

# categories is a list; explode into a long-format table
expanded_rows = []
for _, row in df.iterrows():
    image = row["image"]
    categories = row["categories"]
    level = row["level"]
    gt_score = row["gt_score"]

    if not categories:
        expanded_rows.append({
            "image": image,
            "category": "unknown_category",
            "level": level,
            "gt_score": gt_score
        })
    else:
        for cat in categories:
            expanded_rows.append({
                "image": image,
                "category": cat,
                "level": level,
                "gt_score": gt_score
            })

expanded_df = pd.DataFrame(expanded_rows)

# Ensure gt_score is numeric
expanded_df["gt_score"] = pd.to_numeric(expanded_df["gt_score"], errors="coerce")


# ========= 3. Category distribution horizontal bar chart =========
category_counts = expanded_df["category"].value_counts().sort_values(ascending=True)

plt.figure(figsize=(10, 8))
plt.barh(category_counts.index, category_counts.values)
plt.xlabel("Count")
plt.ylabel("Category")
plt.title("Distribution of Artistic Categories")
plt.tight_layout()
plt.savefig(output_dir / "category_distribution_barh.png", dpi=300)
plt.close()


# ========= 4. Level distribution bar chart =========
level_order = ["poor", "fair", "good", "excellent", "unknown"]
level_counts = expanded_df["level"].value_counts()

ordered_level_counts = [level_counts.get(level, 0) for level in level_order]

plt.figure(figsize=(8, 5))
plt.bar(level_order, ordered_level_counts)
plt.xlabel("Level")
plt.ylabel("Count")
plt.title("Distribution of Quality Levels")
plt.tight_layout()
plt.savefig(output_dir / "level_distribution_bar.png", dpi=300)
plt.close()


# ========= 5. Category x level heatmap =========
crosstab = pd.crosstab(expanded_df["category"], expanded_df["level"])

# Keep a consistent column order
for level in level_order:
    if level not in crosstab.columns:
        crosstab[level] = 0
crosstab = crosstab[level_order]

# Sort by total for easier reading
crosstab["total"] = crosstab.sum(axis=1)
crosstab = crosstab.sort_values("total", ascending=False).drop(columns=["total"])

plt.figure(figsize=(10, max(6, len(crosstab) * 0.45)))
plt.imshow(crosstab.values, aspect="auto")
plt.colorbar(label="Count")
plt.xticks(range(len(crosstab.columns)), crosstab.columns, rotation=45)
plt.yticks(range(len(crosstab.index)), crosstab.index)
plt.xlabel("Level")
plt.ylabel("Category")
plt.title("Category-Level Heatmap")

# Annotate each cell with its value
for i in range(crosstab.shape[0]):
    for j in range(crosstab.shape[1]):
        value = crosstab.iat[i, j]
        plt.text(j, i, str(value), ha="center", va="center", fontsize=8)

plt.tight_layout()
plt.savefig(output_dir / "category_level_heatmap.png", dpi=300)
plt.close()


# ========= 6. gt_score histogram =========
score_series = expanded_df["gt_score"].dropna()

plt.figure(figsize=(8, 5))
plt.hist(score_series, bins=20)
plt.xlabel("gt_score")
plt.ylabel("Frequency")
plt.title("Distribution of gt_score")
plt.tight_layout()
plt.savefig(output_dir / "gt_score_histogram.png", dpi=300)
plt.close()


# ========= 7. gt_score boxplot per category =========
# Sort by sample count to avoid overcrowding when there are many categories
category_order = expanded_df["category"].value_counts().index.tolist()

# Keep only rows that have a score
box_df = expanded_df.dropna(subset=["gt_score"]).copy()
box_df["category"] = pd.Categorical(box_df["category"], categories=category_order, ordered=True)
box_df = box_df.sort_values("category")

data_for_boxplot = []
labels_for_boxplot = []

for cat in category_order:
    scores = box_df.loc[box_df["category"] == cat, "gt_score"].tolist()
    if scores:
        data_for_boxplot.append(scores)
        labels_for_boxplot.append(cat)

plt.figure(figsize=(12, max(6, len(labels_for_boxplot) * 0.4)))
plt.boxplot(data_for_boxplot, tick_labels=labels_for_boxplot, vert=False)
plt.xlabel("gt_score")
plt.ylabel("Category")
plt.title("gt_score Distribution by Category")
plt.tight_layout()
plt.savefig(output_dir / "category_gt_score_boxplot.png", dpi=300)
plt.close()


# ========= 8. Print summary =========
print("=" * 60)
print("Visualization complete. Generated the following images:")
print("- category_distribution_barh.png")
print("- level_distribution_bar.png")
print("- category_level_heatmap.png")
print("- gt_score_histogram.png")
print("- category_gt_score_boxplot.png")
print(f"\nOutput folder: {output_dir}")
print("=" * 60)