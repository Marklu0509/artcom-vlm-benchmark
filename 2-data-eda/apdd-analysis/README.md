# APDD Analysis

This repository contains the code and outputs for a small analysis project on the APDD dataset.

The main purpose of this work is to support later annotation planning by examining:

- the distribution of artistic categories
- the distribution of quality levels
- the score-level distribution within each category
- the overall structure of the dataset through basic visualizations

## Project Goal

This analysis was conducted to better understand the composition of the dataset before annotation work begins.  
In particular, the focus is on checking whether the dataset covers different artistic categories and different score levels in a balanced way, so that later manual annotation can be assigned more reasonably.

## Repository Structure

```text
scripts/          # Python scripts for matching, analysis, and visualization
data/             # Raw or processed data files (optional, depending on upload choice)
outputs/tables/   # Summary tables in CSV format
outputs/figures/  # Visualization results
outputs/mappings/ # JSON mapping files such as category-to-images